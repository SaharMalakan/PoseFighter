"""CLI: Aktionsnetz trainieren und evaluieren (Teil 2) – Datensatz und Training in einer Datei.

    uv run python -m posefighter.train                            # echte Daten aus data/
    uv run python -m posefighter.train --data data_synth --eval   # Synthetik + Leave-one-person-out

Daten: ``<data>/manifest.csv`` (vorher ``dataset_index``) ohne automatisch abgelehnte und im
Review abgelehnte Clips. Labels pro Frame: [Onset, Offset] = Klasse, der Rest idle; Onset/Offset
aus ``<data>/annotations.csv``, sonst aus der automatischen Segmentierung; Sequenz pro Cue, frei
komplett idle; je 2 Frames um Onset und Offset zählen nicht im Loss. Eingabe an jedem Frame:
die letzten 0,5 s als Fenster (:func:`posefighter.core.action.make_window`).

Split nie nach Frames: ab 3 Personen ist eine Person der Test, sonst eine Session.
Ausgabe: ``models/action/model.pt`` + ``model.json`` (aus ``data_synth``: ``models/action_synth``),
Kennzahlen und Confusion Matrix nach ``reports/<modell>/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from posefighter.config import load_config
from posefighter.core.action import (
    WINDOW_POINTS,
    WINDOW_S,
    feature_names,
    frame_features,
    make_window,
)
from posefighter.core.annotations import load_annotations
from posefighter.core.clip_io import Clip, git_commit, load_clip
from posefighter.core.landmarks import JOINT_SETS, MIRROR_PERM
from posefighter.core.normalization import FeatureConfig, camera_facing, normalize_sequence
from posefighter.core.segmentation import SegmentationConfig, cue_windows, segment_window
from posefighter.paths import PROJECT_ROOT, resolve_path

log = logging.getLogger(__name__)

IGNORE = -100  # Frames ohne Loss (um Onset/Offset, abgelehnte oder unbrauchbare Cues)
BOUNDARY_FRAMES = 2  # so viele Frames um Onset und Offset ignorieren
PASSIVE_CLASSES = ("idle", "lean")  # lean wird erkannt, löst aber keine Aktion aus (Laufen: Regel)
TEMPI = (0.85, 1.15)  # Augmentierung: Bewegungstempo
NOISE = 0.002  # Augmentierung: Rauschen auf den Bildkoordinaten (normiert)


@dataclass
class TrainConfig:
    channels: int = 64
    kernel: int = 3
    dilations: tuple[int, ...] = (1, 2, 4)  # Rezeptives Feld 15 der 16 Stützstellen
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 256
    max_epochs: int = 40
    patience: int = 6  # Epochen ohne besseres Macro-F1 der Validierung → Abbruch
    val_fraction: float = 0.2  # Anteil Clips für die Validierung (unter 3 Trainingspersonen)
    threads: int = 4
    seed: int = 0


@dataclass
class Sample:
    """Ein Clip: Merkmale (Original + Augmentierungen) und Labels pro Frame."""

    clip_id: str
    participant: str
    session_id: str
    variants: list[tuple[np.ndarray, np.ndarray]]  # (t_ms [T], Merkmale [T, F]); [0] = Original
    labels: np.ndarray  # int64[T]: Klassenindex oder IGNORE


# ------------------------------------------------------------------------------------------
# Datensatz
# ------------------------------------------------------------------------------------------


def class_list(cfg: dict[str, Any]) -> list[str]:
    """Klassen aus config.yml ohne ``special`` (entfällt bis zur Demo)."""
    return [c for c in cfg.get("labels", []) if c != "special"]


def clip_labels(
    clip: Clip, anns: dict, seg_cfg: SegmentationConfig, classes: list[str]
) -> np.ndarray | None:
    """Labels pro Frame oder ``None``, wenn der Clip nicht ins Training gehört."""
    meta = clip.meta
    clip_id = meta.get("clip_id", "")
    seq = meta.get("mode") == "sequence"
    y = np.full(len(clip), classes.index("idle"), np.int64)
    if not seq:
        ann = anns.get((clip_id, -1))
        if ann is not None and ann.status == "rejected":
            return None
        if meta.get("mode") == "free" or meta.get("label") == "idle":
            return y
    for win in cue_windows(clip):
        ann = anns.get((clip_id, win.cue_index))
        unusable = (ann is not None and ann.status == "rejected") or win.label not in classes
        if not unusable and win.label == "idle":
            continue
        on = off = -1
        if not unusable and ann is not None and ann.onset_frame >= 0 and ann.offset_frame >= 0:
            on, off = ann.onset_frame, ann.offset_frame
        elif not unusable:
            seg = segment_window(clip, win, seg_cfg)[1]
            if seg is not None:
                on, off = seg.onset, seg.offset
        if on < 0:  # abgelehnt, unbekannte Klasse oder kein Onset gefunden
            if not seq:
                return None
            y[win.start : win.end] = IGNORE
            continue
        y[on : off + 1] = classes.index(win.label)
        for b in (on, off):
            y[max(0, b - BOUNDARY_FRAMES) : b + BOUNDARY_FRAMES + 1] = IGNORE
    return y


def clip_features(
    lm_img: np.ndarray, t_ms: np.ndarray, meta: dict, fcfg: FeatureConfig
) -> np.ndarray:
    """Merkmale ``[T, F]`` mit der Kalibrierung aus den Clip-Metadaten."""
    cal = meta.get("calibration") or {}
    feats = normalize_sequence(
        lm_img,
        t_ms,
        meta.get("image_size") or [1280, 720],
        scale=cal.get("torso_len") or None,
        standing_hip_y=cal.get("hip_y"),
        joints=JOINT_SETS.get(fcfg.joint_set, JOINT_SETS["body"]),
        facing=camera_facing(meta.get("camera_side")),  # wie bei der Aufnahme; alt: automatisch
        facing_threshold=fcfg.facing_threshold,
        min_visibility=fcfg.min_visibility,
        max_shoulder_width=fcfg.max_shoulder_width,
    )
    return frame_features(feats, cal.get("head_baseline", 0.0))


def clip_variants(
    clip: Clip, fcfg: FeatureConfig, rng: np.random.Generator
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Original, Links-rechts-Tausch (``LEFT_RIGHT_PAIRS``) und Tempo ×0,85/×1,15, die
    Augmentierungen mit leichtem Rauschen. Ungültige Frames werden NaN."""
    lm = np.asarray(clip.lm_img, np.float64).copy()
    lm[~np.asarray(clip.valid, bool)] = np.nan
    t = np.asarray(clip.t_ms, np.float64)

    def noisy(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        a[..., :2] += rng.normal(0.0, NOISE, a[..., :2].shape)
        return a

    out = [(t, clip_features(lm, t, clip.meta, fcfg))]
    out.append((t, clip_features(noisy(lm[:, MIRROR_PERM]), t, clip.meta, fcfg)))
    out += [(t / k, clip_features(noisy(lm), t / k, clip.meta, fcfg)) for k in TEMPI]
    return out


def load_dataset(
    data_dir: Path, cfg: dict[str, Any], seed: int = 0
) -> tuple[list[Sample], list[str]]:
    """Clips aus ``<data_dir>/manifest.csv``; Klassen ohne einen einzigen Frame entfallen."""
    manifest = data_dir / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(
            f"{manifest} fehlt – zuerst: uv run python -m posefighter.dataset_index "
            f"--raw {data_dir / 'raw'}"
        )
    df = pd.read_csv(manifest)
    n_auto = int((df["status"] != "ok").sum())
    df = df[df["status"] == "ok"]
    anns = load_annotations(data_dir / "annotations.csv")
    seg_cfg = SegmentationConfig.from_config(cfg)
    fcfg = FeatureConfig.from_dict(cfg.get("preprocessing"))
    classes = class_list(cfg)
    rng = np.random.default_rng(seed)
    samples, skipped = [], 0
    for row in df.itertuples():
        clip = load_clip(resolve_path(row.path))
        y = clip_labels(clip, anns, seg_cfg, classes)
        if y is None:
            skipped += 1
            continue
        samples.append(
            Sample(
                clip.meta["clip_id"],
                str(clip.meta["participant"]),
                str(clip.meta["session_id"]),
                clip_variants(clip, fcfg, rng),
                y,
            )
        )
    if not samples:
        raise SystemExit(f"Keine verwendbaren Clips in {manifest}")
    # Klassen ohne Daten (z. B. in der Synthetik crouch/block) weglassen und Labels umnummerieren
    counts = np.bincount(
        np.concatenate([s.labels[s.labels >= 0] for s in samples]), minlength=len(classes)
    )
    present = [c for c, n in zip(classes, counts, strict=True) if n > 0]
    missing = [c for c, n in zip(classes, counts, strict=True) if n == 0]
    remap = np.full(len(classes), IGNORE, np.int64)
    remap[counts > 0] = np.arange(len(present))
    for s in samples:
        s.labels = np.where(s.labels >= 0, remap[np.maximum(s.labels, 0)], IGNORE)
    log.info(
        "%d Clips geladen (%d automatisch abgelehnt, %d abgelehnt/ohne Onset/andere Klasse)",
        len(samples),
        n_auto,
        skipped,
    )
    if missing:
        log.warning("Klassen ohne Daten, nicht im Modell: %s", ", ".join(missing))
    return samples, present


# ------------------------------------------------------------------------------------------
# Split (nie nach Frames)
# ------------------------------------------------------------------------------------------


def split(
    samples: list[Sample], test_person: str | None = None, cfg: TrainConfig | None = None
) -> tuple[list[Sample], list[Sample], list[Sample], str]:
    """``(train, val, test, Beschreibung)``. Ab 3 Personen ist eine Person der Test (Standard:
    die letzte), sonst die Session mit den meisten Klassen. Validierung aus dem Rest: eine Person,
    wenn dort ≥ 3 Personen sind, sonst zufällige Clips."""
    cfg = cfg or TrainConfig()
    persons = sorted({s.participant for s in samples})
    if test_person is None and len(persons) >= 3:
        test_person = persons[-1]
    if test_person is not None:
        test = [s for s in samples if s.participant == test_person]
        desc = f"Testperson {test_person}"
    else:
        sessions = sorted({s.session_id for s in samples})
        if len(sessions) < 2:
            raise SystemExit("Zu wenige Daten für einen Test: mindestens 2 Sessions nötig")

        def n_classes(sid: str) -> int:
            labels = [s.labels for s in samples if s.session_id == sid]
            return len(np.unique(np.concatenate(labels)))

        sid = max(sessions, key=lambda x: (n_classes(x), x))
        test = [s for s in samples if s.session_id == sid]
        desc = f"Testsession {sid}"
    test_ids = {s.clip_id for s in test}
    rest = [s for s in samples if s.clip_id not in test_ids]
    rest_persons = sorted({s.participant for s in rest})
    if len(rest_persons) >= 3:
        val = [s for s in rest if s.participant == rest_persons[-1]]
    else:
        rng = np.random.default_rng(cfg.seed)
        n_val = max(1, round(cfg.val_fraction * len(rest)))
        pick = set(rng.choice(len(rest), n_val, replace=False).tolist())
        val = [s for i, s in enumerate(rest) if i in pick]
    val_ids = {s.clip_id for s in val}
    train = [s for s in rest if s.clip_id not in val_ids]
    return train, val, test, desc


# ------------------------------------------------------------------------------------------
# Fenster, Modell, Training
# ------------------------------------------------------------------------------------------


def norm_stats(train: list[Sample]) -> tuple[np.ndarray, np.ndarray]:
    """Mittelwert und Standardabweichung je Merkmal – nur aus den Trainingsdaten (Original)."""
    feats = np.concatenate([s.variants[0][1] for s in train]).astype(np.float64)
    mean = np.nan_to_num(np.nanmean(feats, axis=0))
    std = np.nan_to_num(np.nanstd(feats, axis=0))
    return mean.astype(np.float32), np.where(std > 1e-6, std, 1.0).astype(np.float32)


def windows(
    samples: list[Sample], mean: np.ndarray, std: np.ndarray, augment: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """``X float32[N, F+1, P]`` (letzter Kanal = Gültigkeitsmaske), ``y int64[N]`` – ein Fenster
    an jedem Frame; Frames mit ``IGNORE`` entfallen."""
    xs, ys = [], []
    for s in samples:
        for t, f in s.variants if augment else s.variants[:1]:
            keep = s.labels != IGNORE
            w, m = make_window(t, (f - mean) / std, t[keep])
            xs.append(np.concatenate([w, m[..., None].astype(np.float32)], axis=-1))
            ys.append(s.labels[keep])
    x = np.ascontiguousarray(np.concatenate(xs).transpose(0, 2, 1))
    return x, np.concatenate(ys)


class ActionNet(nn.Module):
    """Kleines kausales 1D-CNN: 3 Conv-Schichten (64 Kanäle, Kernel 3, links aufgefüllt), dann
    linear auf den letzten Zeitschritt (= aktueller Frame)."""

    def __init__(
        self,
        n_in: int,
        n_classes: int,
        channels: int = 64,
        kernel: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c = n_in
        for d in dilations:
            layers += [
                nn.ConstantPad1d(((kernel - 1) * d, 0), 0.0),
                nn.Conv1d(c, channels, kernel, dilation=d),
                nn.ReLU(),
            ]
            c = channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, P] → [B, K]
        return self.head(self.body(x)[:, :, -1])


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def predict(model: nn.Module, x: np.ndarray, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(torch.from_numpy(x[i : i + batch])).argmax(1).numpy())
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, Any]:
    """Accuracy, Macro-F1 (über Klassen mit Testdaten) und Confusion Matrix (Zeile = wahr)."""
    cm = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    precision = tp / np.maximum(predicted, 1)
    recall = tp / np.maximum(support, 1)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall + 1e-12), 0)
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1[support > 0].mean()) if (support > 0).any() else 0.0,
        "f1": f1.round(4).tolist(),
        "confusion": cm.tolist(),
    }


def fit(
    train: list[Sample], val: list[Sample], n_classes: int, cfg: TrainConfig
) -> tuple[ActionNet, np.ndarray, np.ndarray, dict[str, Any]]:
    """Training mit frühem Abbruch auf Val-Macro-F1 → ``(model, mean, std, info)``."""
    torch.manual_seed(cfg.seed)
    mean, std = norm_stats(train)
    x_tr, y_tr = windows(train, mean, std, augment=True)
    x_va, y_va = windows(val, mean, std)
    counts = np.bincount(y_tr, minlength=n_classes)
    weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    model = ActionNet(x_tr.shape[1], n_classes, cfg.channels, cfg.kernel, cfg.dilations)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    gen = torch.Generator().manual_seed(cfg.seed)
    best_f1, best_epoch, best_state = -1.0, 0, copy.deepcopy(model.state_dict())
    log.info("Training: %d Fenster (mit Augmentierung), Validierung: %d", len(yt), len(y_va))
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(yt), generator=gen)
        total = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        f1 = metrics(y_va, predict(model, x_va), n_classes)["macro_f1"]
        log.info("Epoche %2d: Loss %.4f, Val-Macro-F1 %.3f", epoch, total / len(yt), f1)
        if f1 > best_f1:
            best_f1, best_epoch, best_state = f1, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    info = {
        "best_epoch": best_epoch,
        "epochs": epoch,
        "val_macro_f1": round(best_f1, 4),
        "class_weights": weights.round(4).tolist(),
        "n_train_windows": len(yt),
    }
    return model, mean, std, info


def evaluate(
    model: nn.Module, samples: list[Sample], mean: np.ndarray, std: np.ndarray, n_classes: int
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    x, y = windows(samples, mean, std)
    pred = predict(model, x)
    return metrics(y, pred, n_classes), y, pred


# ------------------------------------------------------------------------------------------
# Ausgabe
# ------------------------------------------------------------------------------------------


def output_name(data_dir: Path) -> str:
    """``action`` für data/, sonst z. B. ``action_synth`` für data_synth/."""
    if data_dir.resolve() == (PROJECT_ROOT / "data").resolve():
        return "action"
    return "action_" + data_dir.name.removeprefix("data_")


def plot_confusion(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    k = len(classes)
    fig, ax = plt.subplots(figsize=(1.6 + 1.0 * k, 1.2 + 0.9 * k))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            color = "white" if norm[i, j] > 0.5 else "black"
            ax.text(
                j,
                i,
                f"{norm[i, j]:.2f}\n{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=8,
                color=color,
            )
    ax.set_xticks(range(k), classes, rotation=45, ha="right")
    ax.set_yticks(range(k), classes)
    ax.set_xlabel("vorhergesagt")
    ax.set_ylabel("tatsächlich")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_model(
    out_dir: Path,
    model: ActionNet,
    classes: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    cfg: TrainConfig,
    extra: dict[str, Any],
) -> None:
    """``model.pt`` (state_dict) und ``model.json`` (alles, was die Live-Erkennung braucht)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    fcfg = FeatureConfig.from_dict(load_config().get("preprocessing"))
    meta = {
        "classes": classes,
        "passive_classes": [c for c in PASSIVE_CLASSES if c in classes],
        "feature_names": feature_names(JOINT_SETS.get(fcfg.joint_set, JOINT_SETS["body"])),
        "mask_channel": True,  # letzter Eingangskanal = Gültigkeitsmaske von make_window
        "head_baseline_subtracted": True,
        "window": {"window_s": WINDOW_S, "n_points": WINDOW_POINTS},
        "mean": mean.tolist(),
        "std": std.tolist(),
        "model": {
            "type": "causal_cnn",
            "channels": cfg.channels,
            "kernel": cfg.kernel,
            "dilations": list(cfg.dilations),
            "n_params": n_params(model),
        },
        "train_config": asdict(cfg),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "torch_version": torch.__version__,
        **extra,
    }
    (out_dir / "model.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _fmt(m: dict[str, Any]) -> str:
    return f"Accuracy {m['accuracy']:.3f}, Macro-F1 {m['macro_f1']:.3f}"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", default="data", help="Datenordner mit raw/, manifest.csv")
    parser.add_argument(
        "--eval", action="store_true", help="zusätzlich Leave-one-person-out-Evaluation"
    )
    args = parser.parse_args(argv)
    cfg = TrainConfig()
    torch.set_num_threads(cfg.threads)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    start = time.perf_counter()

    data_dir = resolve_path(args.data)
    name = output_name(data_dir)
    report_dir = PROJECT_ROOT / "reports" / name
    samples, classes = load_dataset(data_dir, load_config(), cfg.seed)
    k = len(classes)
    print(f"Klassen: {', '.join(classes)} (Zufall: Macro-F1 ≈ {1 / k:.2f})")

    # Endmodell: Split nach Person bzw. Session
    train, val, test, desc = split(samples, cfg=cfg)
    print(f"Split: {desc}; Clips Training/Validierung/Test = {len(train)}/{len(val)}/{len(test)}")
    model, mean, std, info = fit(train, val, k, cfg)
    test_m, test_y, test_pred = evaluate(model, test, mean, std, k)
    print(f"Test ({desc}): {_fmt(test_m)} – {n_params(model)} Parameter")
    report: dict[str, Any] = {
        "data": args.data,
        "classes": classes,
        "split": desc,
        "test": test_m,
        "train": info,
    }
    plot_confusion(
        np.array(test_m["confusion"]),
        classes,
        f"{desc}: {_fmt(test_m)}",
        report_dir / "confusion_test.png",
    )
    model_dir = PROJECT_ROOT / "models" / name
    save_model(
        model_dir,
        model,
        classes,
        mean,
        std,
        cfg,
        {
            "data": args.data,
            "split": desc,
            "test": {k_: test_m[k_] for k_ in ("accuracy", "macro_f1", "f1")},
            "train": info,
        },
    )

    if args.eval:
        persons = sorted({s.participant for s in samples})
        if len(persons) < 2:
            log.warning("Leave-one-person-out braucht mindestens 2 Personen")
        else:
            folds, y_all, p_all = [], [], []
            for person in persons:
                if desc == f"Testperson {person}":  # identisch mit dem Endmodell
                    res, y, pred = test_m, test_y, test_pred
                else:
                    tr, va, te, _ = split(samples, test_person=person, cfg=cfg)
                    m_, mu, sd, _ = fit(tr, va, k, cfg)
                    res, y, pred = evaluate(m_, te, mu, sd, k)
                folds.append({"person": person, **res})
                y_all.append(y)
                p_all.append(pred)
            total = metrics(np.concatenate(y_all), np.concatenate(p_all), k)
            print("\nLeave-one-person-out:")
            for f in folds:
                print(f"  {f['person']}: {_fmt(f)}")
            mean_f1 = float(np.mean([f["macro_f1"] for f in folds]))
            print(f"  gesamt: {_fmt(total)}; Mittel Macro-F1 über Personen {mean_f1:.3f}")
            print(
                "  F1 je Klasse: "
                + ", ".join(f"{c} {v:.2f}" for c, v in zip(classes, total["f1"], strict=True))
            )
            report["lopo"] = {"folds": folds, "total": total, "mean_macro_f1": mean_f1}
            plot_confusion(
                np.array(total["confusion"]),
                classes,
                f"Leave-one-person-out: {_fmt(total)}",
                report_dir / "confusion_lopo.png",
            )

    report["runtime_s"] = round(time.perf_counter() - start, 1)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nModell → {model_dir}\nBericht → {report_dir}\nLaufzeit {report['runtime_s']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
