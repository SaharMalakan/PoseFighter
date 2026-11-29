"""CLI: Aktionsnetz trainieren und evaluieren (Teil 2) – Datensatz und Training in einer Datei.

    uv run python -m posefighter.train --compare --atlas   # Varianten vergleichen, bestes speichern
    uv run python -m posefighter.train --eval              # nur die eingestellte Variante prüfen
    uv run python -m posefighter.train --data data_synth --eval

Daten: ``<data>/manifest.csv`` (vorher ``dataset_index``) ohne automatisch abgelehnte, im Review
abgelehnte und Clips unter ``train.min_fps`` (config.yml). Labels pro Frame **am Höhepunkt**
(:func:`peak_core`, Tempo und Zeitpunkt egal): Kernfenster = Klasse, 0,15 s davor/danach ohne
Loss, der Rest idle; gesucht wird im Segment der automatischen Segmentierung (bzw. aus
``annotations.csv``). Eingabe an jedem Frame: die letzten ``window_s`` als Fenster mit
Gelenkgeschwindigkeiten (:func:`posefighter.core.action.make_window`).

Evaluation nie nach Frames: eine Person bzw. (unter 2 Personen) eine Session ist jeweils der Test,
in alle Richtungen; berichtet wird der Mittelwert. Das finale Modell lernt danach auf ALLEN Daten
(Epochen = Mittel der besten Epochen der Evaluation). Ausgabe: ``models/action/model.pt`` +
``model.json`` (aus ``data_synth``: ``models/action_synth``), Bericht, Confusion Matrix und
Klassen-Atlas nach ``reports/<modell>/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from posefighter.config import load_config
from posefighter.core.action import (
    SCALAR_FEATURES,
    WINDOW_POINTS,
    WINDOW_S,
    ActionNet,
    feature_names,
    frame_features,
    make_window,
)
from posefighter.core.annotations import load_annotations
from posefighter.core.clip_io import Clip, git_commit, load_clip
from posefighter.core.landmarks import EDGES, JOINT_SETS, MIRROR_PERM
from posefighter.core.normalization import (
    FeatureConfig,
    TurnConfig,
    TurnDetector,
    camera_facing,
    normalize_sequence,
    turn_metrics,
)
from posefighter.core.segmentation import SegmentationConfig, cue_windows, segment_window
from posefighter.paths import PROJECT_ROOT, resolve_path

log = logging.getLogger(__name__)

IGNORE = -100  # Frames ohne Loss (Grauzone um das Kernfenster, unbrauchbare Cues)
BOUNDARY_FRAMES = 2  # ohne Merkmale (alter Weg): so viele Frames um Onset und Offset ignorieren
PASSIVE_CLASSES = ("idle", "lean")  # lean wird erkannt, löst aber keine Aktion aus (Laufen: Regel)
# Labels am Höhepunkt (Tempo und Zeitpunkt egal, siehe peak_core)
IMPULSE_CLASSES = ("punch", "kick", "jump", "special")  # sonst Halte-Klassen: crouch, block, lean
CORE_S = (0.30, 0.10)  # Impuls: Kernfenster [Höhepunkt − 0,30 s, Höhepunkt + 0,10 s]
GREY_S = 0.15  # davor und danach ohne Loss
MIN_PEAK = {"punch": 0.3, "special": 0.3, "kick": 0.3, "jump": 0.08, "crouch": 0.15, "block": 0.3}
# Augmentierung (nur Training, zufällig pro Epoche und Clip)
AUG_TEMPO = (0.7, 1.4)  # Zeitachse strecken/stauchen
AUG_SCALE = 0.10  # Skalierung ±10 %
AUG_ROTATE_DEG = 8.0  # Drehung um die Hüfte
AUG_NOISE = 0.02  # Gauß-Rauschen auf den Gelenken (Rumpflängen)
AUG_DROPOUT = 0.05  # Anteil der Gelenke, die je Fenster wegfallen (wie Verdeckung)
AUG_SHIFT_S = 0.1  # Zeitversatz Fenster ↔ Label


@dataclass
class TrainConfig:
    channels: int = 64
    kernel: int = 3
    dilations: tuple[int, ...] = (1, 2, 4)  # Rezeptives Feld 15 der 16 Stützstellen
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 256
    max_epochs: int = 30
    patience: int = 6  # Epochen ohne besseres Macro-F1 der Validierung → Abbruch
    val_fraction: float = 0.2  # Anteil Trainings-Clips für den frühen Abbruch
    threads: int = 4
    seed: int = 0
    window_s: float = 0.8  # Vergleich 2026-11-29: 0,8 s besser als 0,5 s (docs/entscheidungen.md)
    n_points: int = WINDOW_POINTS
    velocity: bool = True  # Gelenkgeschwindigkeiten als zusätzliche Kanäle
    augment: bool = True
    copies: int = 2  # augmentierte Kopien je Clip und Epoche

    @property
    def name(self) -> str:
        return f"Fenster {self.window_s:.1f} s, Augmentation {'an' if self.augment else 'aus'}"


@dataclass
class Sample:
    """Ein Clip: Merkmale (Original + Links-rechts-Tausch) und Labels pro Frame."""

    clip_id: str
    participant: str
    session_id: str
    variants: list[tuple[np.ndarray, np.ndarray]]  # (t_ms [T], Merkmale [T, F]); [0] = Original
    labels: np.ndarray  # int64[T]: Klassenindex oder IGNORE


# ------------------------------------------------------------------------------------------
# Datensatz
# ------------------------------------------------------------------------------------------


def class_list(cfg: dict[str, Any]) -> list[str]:
    """Klassen aus config.yml (``special`` = Projektil)."""
    return list(cfg.get("labels", []))


def _smooth(x: np.ndarray, n: int = 5) -> np.ndarray:
    """Zentriertes gleitendes Mittel über ``n`` Frames, NaN-fest (nur offline für die Labels)."""
    ok = np.isfinite(x)
    k = np.ones(n)
    num = np.convolve(np.where(ok, x, 0.0), k, "same")
    den = np.convolve(ok.astype(np.float64), k, "same")
    return np.where(ok & (den > 0), num / np.maximum(den, 1), np.nan)


def class_signal(label: str, f: np.ndarray, names: list[str]) -> np.ndarray:
    """Signal ``[T]`` (Rumpflängen, Körperframe), dessen Höhepunkt die Aktion markiert –
    geglättet (5 Frames), damit kein einzelner Ausreißer-Frame der Höhepunkt ist."""
    return _smooth(_raw_signal(label, f, names))


def _raw_signal(label: str, f: np.ndarray, names: list[str]) -> np.ndarray:
    col = {n: i for i, n in enumerate(names)}

    def g(name: str) -> np.ndarray:
        return np.asarray(f[:, col[name]], np.float64)

    if label in ("punch", "special"):  # vordere Hand vor der Schultermitte (Richtung TV)
        shoulders = (g("left_shoulder_x") + g("right_shoulder_x")) / 2
        return np.fmax(g("left_wrist_x"), g("right_wrist_x")) - shoulders
    if label == "kick":  # Fuß am höchsten bzw. am weitesten vorn
        parts = [g(f"{s}_{j}_x") + g(f"{s}_{j}_y") for s in ("left", "right")
                 for j in ("ankle", "foot_index")]  # fmt: skip
        return np.fmax.reduce(parts)
    if label == "jump":
        return g("root_height")
    if label == "crouch":
        return -g("root_height")
    if label == "block":  # Handgelenke hoch (vor dem Gesicht)
        return (g("left_wrist_y") + g("right_wrist_y")) / 2 - g("nose_y")
    if label == "lean":  # Kopfversatz minus Kalibrierungs-Baseline
        return np.abs(g("head_offset"))
    raise ValueError(label)


def peak_core(
    label: str,
    signal: np.ndarray,
    t_ms: np.ndarray,
    lo: int,
    hi: int,
    turned: np.ndarray | None = None,
    enter_threshold: float = 0.30,
) -> tuple[int, int, int] | None:
    """Kernfenster ``(start, ende, höhepunkt)`` (Frames, inklusive) oder ``None`` (kein
    Höhepunkt in ``[lo, hi)``). Impuls-Klassen: [Höhepunkt − 0,30 s, + 0,10 s]; Halte-Klassen:
    zusammenhängende Phase um den Höhepunkt über 50 % der Spitze (lean: über enter_threshold).
    Ruhe = 25-%-Quantil des Signals im Clip; der Höhepunkt muss ``MIN_PEAK`` darüber liegen."""
    s = np.asarray(signal, np.float64)
    if not np.isfinite(s).any():
        return None
    base = 0.0 if label == "lean" else float(np.nanpercentile(s, 25))
    search = s.copy()
    if label == "special":  # Projektil nur in gedrehter Haltung
        search = np.where(np.asarray(turned, bool), s, np.nan)
    region = search[lo:hi]
    if not np.isfinite(region).any():
        return None
    p = lo + int(np.nanargmax(region))
    amp = s[p] - base
    if label == "lean":
        if s[p] <= enter_threshold:
            return None
        inside = s > enter_threshold
    else:
        if amp < MIN_PEAK[label]:
            return None
        inside = (s - base) > 0.5 * amp
    t = np.asarray(t_ms, np.float64)
    if label in IMPULSE_CLASSES:
        on = int(np.searchsorted(t, t[p] - 1000 * CORE_S[0]))
        off = int(np.searchsorted(t, t[p] + 1000 * CORE_S[1], side="right")) - 1
        return on, off, p
    on = off = p
    while on > 0 and inside[on - 1]:
        on -= 1
    while off < len(s) - 1 and inside[off + 1]:
        off += 1
    return on, off, p


def clip_turned(clip: Clip, turn_cfg: TurnConfig) -> np.ndarray:
    """Regel „gedreht“ pro Frame (wie live, :class:`TurnDetector`)."""
    det = TurnDetector(turn_cfg)
    size = clip.meta.get("image_size") or [1280, 720]
    out = np.zeros(len(clip), bool)
    for i in range(len(clip)):
        if clip.valid[i]:
            out[i] = det.update(turn_metrics(clip.lm_img[i], size), float(clip.t_ms[i]) / 1000)
    return out


def clip_labels(
    clip: Clip,
    anns: dict,
    seg_cfg: SegmentationConfig,
    classes: list[str],
    feats: np.ndarray | None = None,
    turn_cfg: TurnConfig | None = None,
    enter_threshold: float = 0.30,
    stats: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Labels pro Frame oder ``None``, wenn der Clip nicht ins Training gehört.

    Gesucht wird im Segment der automatischen Segmentierung (bzw. aus dem Review); gelabelt wird
    nur das Kernfenster am Höhepunkt (:func:`peak_core`), ``GREY_S`` davor und danach zählen
    nicht im Loss, der Rest ist idle. Ohne ``feats`` (alte Tests): ganzes Segment."""
    meta = clip.meta
    clip_id = meta.get("clip_id", "")
    seq = meta.get("mode") == "sequence"
    stats = stats if stats is not None else {}
    y = np.full(len(clip), classes.index("idle"), np.int64)
    if not seq:
        ann = anns.get((clip_id, -1))
        if ann is not None and ann.status == "rejected":
            stats["rejected"] = stats.get("rejected", 0) + 1
            return None
        if meta.get("mode") == "free" or meta.get("label") == "idle":
            return y
    names = feature_names()
    turned = None
    t = np.asarray(clip.t_ms, np.float64)
    for win in cue_windows(clip):
        ann = anns.get((clip_id, win.cue_index))
        unusable = (ann is not None and ann.status == "rejected") or win.label not in classes
        if not unusable and win.label == "idle":
            continue
        on = off = -1
        reason = "rejected"
        if not unusable and ann is not None and ann.onset_frame >= 0 and ann.offset_frame >= 0:
            on, off = ann.onset_frame, ann.offset_frame
        elif not unusable:
            seg = segment_window(clip, win, seg_cfg)[1]
            reason = "no_onset"
            if seg is not None:
                on, off = seg.onset, seg.offset
        if on >= 0 and feats is not None:
            if win.label == "special" and turned is None:
                turned = clip_turned(clip, turn_cfg or TurnConfig())
            signal = class_signal(win.label, feats, names)
            core = peak_core(win.label, signal, t, on, off + 1, turned, enter_threshold)
            on, off = (core[0], core[1]) if core else (-1, -1)
            reason = "no_peak"
        if on < 0:  # abgelehnt, unbekannte Klasse, kein Onset oder kein Höhepunkt
            stats[reason] = stats.get(reason, 0) + 1
            if not seq:
                return None
            y[win.start : win.end] = IGNORE
            continue
        y[on : off + 1] = classes.index(win.label)
        stats.setdefault("durations", {}).setdefault(win.label, []).append(
            (t[off] - t[on]) / 1000.0
        )
        if feats is None:
            for b in (on, off):
                y[max(0, b - BOUNDARY_FRAMES) : b + BOUNDARY_FRAMES + 1] = IGNORE
            continue
        grey = (t >= t[on] - 1000 * GREY_S) & (t <= t[off] + 1000 * GREY_S)
        grey[on : off + 1] = False
        y[grey] = IGNORE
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


def clip_variants(clip: Clip, fcfg: FeatureConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    """Original und Links-rechts-Tausch (``MIRROR_PERM``); ungültige Frames werden NaN. Tempo,
    Skalierung usw. kommen erst beim Training zufällig dazu (:func:`augment_features`)."""
    lm = np.asarray(clip.lm_img, np.float64).copy()
    lm[~np.asarray(clip.valid, bool)] = np.nan
    t = np.asarray(clip.t_ms, np.float64)
    return [
        (t, clip_features(lm, t, clip.meta, fcfg)),
        (t, clip_features(lm[:, MIRROR_PERM], t, clip.meta, fcfg)),
    ]


def load_dataset(
    data_dir: Path, cfg: dict[str, Any], seed: int = 0
) -> tuple[list[Sample], list[str], dict[str, Any]]:
    """Clips aus ``<data_dir>/manifest.csv`` → ``(samples, klassen, statistik)``; Klassen ohne
    einen einzigen Frame entfallen."""
    manifest = data_dir / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(
            f"{manifest} fehlt – zuerst: uv run python -m posefighter.dataset_index "
            f"--raw {data_dir / 'raw'}"
        )
    df = pd.read_csv(manifest)
    n_auto = int((df["status"] != "ok").sum())
    df = df[df["status"] == "ok"]
    min_fps = float((cfg.get("train") or {}).get("min_fps") or 0)
    slow = df["fps"] < min_fps
    if slow.any():
        log.info(
            "%d Clips unter train.min_fps %.0f übersprungen (Sessions %s)",
            int(slow.sum()),
            min_fps,
            ", ".join(sorted(df.loc[slow, "session_id"].unique())),
        )
    df = df[~slow]
    anns = load_annotations(data_dir / "annotations.csv")
    seg_cfg = SegmentationConfig.from_config(cfg)
    fcfg = FeatureConfig.from_dict(cfg.get("preprocessing"))
    turn_cfg = TurnConfig.from_dict(cfg.get("projectile"))
    enter = float((cfg.get("locomotion") or {}).get("enter_threshold", 0.30))
    classes = class_list(cfg)
    stats: dict[str, Any] = {"auto_rejected": n_auto, "below_min_fps": int(slow.sum())}
    samples = []
    for row in df.itertuples():
        clip = load_clip(resolve_path(row.path))
        variants = clip_variants(clip, fcfg)
        y = clip_labels(clip, anns, seg_cfg, classes, variants[0][1], turn_cfg, enter, stats)
        if y is None:
            continue
        samples.append(
            Sample(
                clip.meta["clip_id"],
                str(clip.meta["participant"]),
                str(clip.meta["session_id"]),
                variants,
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
        "%d Clips geladen; übersprungen: %d automatisch abgelehnt, %d unter min_fps, "
        "%d im Review abgelehnt, %d ohne Onset, %d ohne Höhepunkt",
        len(samples),
        n_auto,
        stats["below_min_fps"],
        stats.get("rejected", 0),
        stats.get("no_onset", 0),
        stats.get("no_peak", 0),
    )
    if missing:
        log.warning("Klassen ohne Daten, nicht im Modell: %s", ", ".join(missing))
    return samples, present, stats


def print_durations(stats: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Dauer der Kernfenster pro Klasse (Median, P10–P90) – zur Kontrolle der Labels."""
    out = {}
    print("Kernfenster je Klasse (Sekunden):")
    for label, d in sorted(stats.get("durations", {}).items()):
        d = np.asarray(d)
        q = np.percentile(d, [10, 50, 90])
        out[label] = {"n": len(d), "p10": q[0], "median": q[1], "p90": q[2]}
        print(f"  {label:8s} n={len(d):3d}  Median {q[1]:.2f}  P10–P90 {q[0]:.2f}–{q[2]:.2f}")
    return out


# ------------------------------------------------------------------------------------------
# Evaluation nie nach Frames: Person bzw. Session als Test
# ------------------------------------------------------------------------------------------


def folds(samples: list[Sample]) -> list[tuple[str, list[Sample], list[Sample]]]:
    """``[(Beschreibung, rest, test)]``: ab 2 Personen jede Person einmal der Test, sonst jede
    Session (bei 2 Sessions: in beide Richtungen)."""
    persons = sorted({s.participant for s in samples})

    def key(s: Sample) -> str:
        return s.participant if len(persons) >= 2 else s.session_id

    groups = sorted({key(s) for s in samples})
    if len(groups) < 2:
        raise SystemExit("Zu wenige Daten für einen Test: mindestens 2 Sessions nötig")
    kind = "Testperson" if len(persons) >= 2 else "Testsession"
    return [
        (f"{kind} {g}", [s for s in samples if key(s) != g], [s for s in samples if key(s) == g])
        for g in groups
    ]


def val_split(samples: list[Sample], cfg: TrainConfig) -> tuple[list[Sample], list[Sample]]:
    """Zufällige Clips für den frühen Abbruch → ``(train, val)``."""
    rng = np.random.default_rng(cfg.seed)
    n_val = max(1, round(cfg.val_fraction * len(samples)))
    pick = set(rng.choice(len(samples), n_val, replace=False).tolist())
    val = [s for i, s in enumerate(samples) if i in pick]
    return [s for i, s in enumerate(samples) if i not in pick], val


# ------------------------------------------------------------------------------------------
# Fenster, Augmentierung, Training
# ------------------------------------------------------------------------------------------


def n_joint_cols() -> int:
    return len(feature_names()) - len(SCALAR_FEATURES)


def norm_stats(train: list[Sample]) -> tuple[np.ndarray, np.ndarray]:
    """Mittelwert und Standardabweichung je Merkmal – nur aus den Trainingsdaten (Original)."""
    feats = np.concatenate([s.variants[0][1] for s in train]).astype(np.float64)
    mean = np.nan_to_num(np.nanmean(feats, axis=0))
    std = np.nan_to_num(np.nanstd(feats, axis=0))
    return mean.astype(np.float32), np.where(std > 1e-6, std, 1.0).astype(np.float32)


def augment_features(
    t: np.ndarray, f: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, float]:
    """Tempo, Skalierung, Drehung um die Hüfte, Rauschen; dazu ein Zeitversatz (ms) zwischen
    Fenster und Label → ``(t, merkmale, versatz)``."""
    nj = n_joint_cols()
    k = rng.uniform(*AUG_TEMPO)
    sc = 1.0 + rng.uniform(-AUG_SCALE, AUG_SCALE)
    a = np.deg2rad(rng.uniform(-AUG_ROTATE_DEG, AUG_ROTATE_DEG))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    f = np.asarray(f, np.float64).copy()
    xy = f[:, :nj].reshape(len(f), -1, 2) @ rot.T * sc  # Gelenke sind hüftzentriert
    f[:, :nj] = (xy + rng.normal(0.0, AUG_NOISE, xy.shape)).reshape(len(f), -1)
    f[:, nj:] *= sc  # Hüftgeschwindigkeit, -höhe, Kopfversatz, Knöchelhub
    f[:, nj : nj + 2] *= k  # Hüftgeschwindigkeit wächst mit dem Tempo
    return t / k, f.astype(np.float32), 1000.0 * rng.uniform(-AUG_SHIFT_S, AUG_SHIFT_S)


def windows(
    samples: list[Sample],
    mean: np.ndarray,
    std: np.ndarray,
    cfg: TrainConfig,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``X float32[N, C, P]`` (Merkmale, Geschwindigkeiten, letzter Kanal = Gültigkeitsmaske),
    ``y int64[N]`` – ein Fenster an jedem Frame ohne ``IGNORE``. Mit ``rng``: ``cfg.copies``
    zufällig augmentierte Kopien je Clip (Original/Tausch, Tempo, …, Gelenk-Dropout)."""
    nj = n_joint_cols()
    n_vel = nj if cfg.velocity else 0
    xs, ys = [], []
    for s in samples:
        keep = s.labels != IGNORE
        if not keep.any():
            continue
        for c in range(cfg.copies if rng is not None else 1):
            t, f = s.variants[c % len(s.variants)] if rng is not None else s.variants[0]
            shift = 0.0
            if rng is not None:
                t, f, shift = augment_features(t, f, rng)
            w, m = make_window(
                t, (f - mean) / std, t[keep] + shift, cfg.window_s, cfg.n_points, n_vel
            )
            x = np.concatenate([w, m[..., None].astype(np.float32)], axis=-1)
            if rng is not None:  # Gelenk-Dropout: x, y (und Geschwindigkeit) eines Gelenks = 0
                drop = np.repeat(rng.random((len(x), nj // 2)) < AUG_DROPOUT, 2, axis=1)
                chan = np.zeros((len(x), x.shape[-1]), bool)
                chan[:, :nj] = drop
                if n_vel:
                    chan[:, len(mean) : len(mean) + nj] = drop
                x[np.broadcast_to(chan[:, None, :], x.shape)] = 0.0
            xs.append(x)
            ys.append(s.labels[keep])
    x = np.ascontiguousarray(np.concatenate(xs).transpose(0, 2, 1))
    return x, np.concatenate(ys)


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
    train: list[Sample],
    val: list[Sample] | None,
    n_classes: int,
    cfg: TrainConfig,
    epochs: int | None = None,
) -> tuple[ActionNet, np.ndarray, np.ndarray, dict[str, Any]]:
    """Training → ``(model, mean, std, info)``. Mit ``val``: früher Abbruch auf Val-Macro-F1,
    ohne (finales Modell auf allen Daten): genau ``epochs`` Epochen."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed) if cfg.augment else None
    mean, std = norm_stats(train)
    x_tr, y_tr = windows(train, mean, std, cfg, rng)
    x_va, y_va = windows(val, mean, std, cfg) if val else (None, None)
    counts = np.bincount(y_tr, minlength=n_classes)
    weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    model = ActionNet(x_tr.shape[1], n_classes, cfg.channels, cfg.kernel, cfg.dilations)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    best_f1, best_epoch, best_state = -1.0, 0, copy.deepcopy(model.state_dict())
    n_epochs = epochs or cfg.max_epochs
    log.info(
        "%s: %d Fenster pro Epoche, Validierung %d",
        cfg.name,
        len(y_tr),
        0 if y_va is None else len(y_va),
    )
    for epoch in range(1, n_epochs + 1):
        if rng is not None and epoch > 1:  # jede Epoche neu augmentiert
            x_tr, y_tr = windows(train, mean, std, cfg, rng)
        xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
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
        if x_va is None:
            log.info("Epoche %2d: Loss %.4f", epoch, total / len(yt))
            best_epoch = epoch
            continue
        f1 = metrics(y_va, predict(model, x_va), n_classes)["macro_f1"]
        log.info("Epoche %2d: Loss %.4f, Val-Macro-F1 %.3f", epoch, total / len(yt), f1)
        if f1 > best_f1:
            best_f1, best_epoch, best_state = f1, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            break
    if x_va is not None:
        model.load_state_dict(best_state)
    info = {
        "best_epoch": best_epoch,
        "epochs": epoch,
        "val_macro_f1": round(best_f1, 4) if x_va is not None else None,
        "class_weights": weights.round(4).tolist(),
        "n_train_windows": len(y_tr),
    }
    return model, mean, std, info


def evaluate(
    model: nn.Module,
    samples: list[Sample],
    mean: np.ndarray,
    std: np.ndarray,
    n_classes: int,
    cfg: TrainConfig,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    x, y = windows(samples, mean, std, cfg)
    pred = predict(model, x)
    return metrics(y, pred, n_classes), y, pred


def cross_validate(samples: list[Sample], k: int, cfg: TrainConfig) -> dict[str, Any]:
    """Jede Person bzw. Session einmal als Test (:func:`folds`); Mittelwert über die Folds."""
    out, y_all, p_all = [], [], []
    for desc, rest, test in folds(samples):
        tr, va = val_split(rest, cfg)
        model, mu, sd, info = fit(tr, va, k, cfg)
        res, y, pred = evaluate(model, test, mu, sd, k, cfg)
        out.append({"test": desc, "best_epoch": info["best_epoch"], **res})
        y_all.append(y)
        p_all.append(pred)
        print(f"  {cfg.name} | {desc}: {_fmt(res)}")
    return {
        "config": cfg.name,
        "folds": out,
        "total": metrics(np.concatenate(y_all), np.concatenate(p_all), k),
        "mean_macro_f1": float(np.mean([f["macro_f1"] for f in out])),
        "best_epochs": [f["best_epoch"] for f in out],
    }


# ------------------------------------------------------------------------------------------
# Ausgabe
# ------------------------------------------------------------------------------------------


def output_name(data_dir: Path) -> str:
    """``action`` für data/, sonst z. B. ``action_synth`` für data_synth/."""
    if data_dir.resolve() == (PROJECT_ROOT / "data").resolve():
        return "action"
    return "action_" + data_dir.name.removeprefix("data_")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_confusion(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    plt = _plt()
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    k = len(classes)
    fig, ax = plt.subplots(figsize=(1.6 + 1.0 * k, 1.2 + 0.9 * k))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            color = "white" if norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{norm[i, j]:.2f}\n{cm[i, j]}", ha="center", va="center",
                    fontsize=8, color=color)  # fmt: skip
    ax.set_xticks(range(k), classes, rotation=45, ha="right")
    ax.set_yticks(range(k), classes)
    ax.set_xlabel("vorhergesagt")
    ax.set_ylabel("tatsächlich")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


ATLAS_CURVES = (("signal", "Höhepunkt-Signal"), ("root_height", "Hüfthöhe"),
                ("head_offset", "Kopfversatz"), ("ankle_lift", "Knöchelhub"))  # fmt: skip


def plot_atlas(
    samples: list[Sample], classes: list[str], out_dir: Path, display: dict[str, str]
) -> list[Path]:
    """Klassen-Atlas: pro Klasse alle Clips am Höhepunkt ausgerichtet übereinander (Merkmale
    über der Zeit, Mittelwert ± Streuband) und die Strichfiguren am Höhepunkt (halbtransparent,
    dazu die Mittelwert-Figur). Ein PNG pro Klasse."""
    plt = _plt()
    names = feature_names()
    col = {n: i for i, n in enumerate(names)}
    body = JOINT_SETS["body"]
    pos = {lm: i for i, lm in enumerate(body)}
    edges = [(pos[a], pos[b]) for a, b in EDGES if a in pos and b in pos]
    grid = np.linspace(-800.0, 800.0, 81)
    nj = n_joint_cols()
    paths = []
    for ci, c in enumerate(classes):
        if c == "idle":
            continue
        curves, figures = [], []
        for s in samples:
            core = np.flatnonzero(s.labels == ci)
            if not len(core):
                continue
            core = core[: int(np.argmax(np.diff(np.r_[core, core[-1] + 2]) > 1)) + 1]  # 1. Fenster
            t, f = s.variants[0]
            sig = class_signal(c, f, names)
            p = int(core[np.nanargmax(np.where(np.isfinite(sig[core]), sig[core], -np.inf))])
            rows = [np.interp(t[p] + grid, t, sig)]
            rows += [np.interp(t[p] + grid, t, f[:, col[n]]) for n, _ in ATLAS_CURVES[1:]]
            curves.append(rows)
            figures.append(f[p, :nj].reshape(-1, 2))
        if not curves:
            continue
        cur, figs = np.asarray(curves), np.asarray(figures)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), width_ratios=[1.6, 1])
        if c in IMPULSE_CLASSES:
            ax1.axvspan(-1000 * CORE_S[0], 1000 * CORE_S[1], color="0.9", label="Kernfenster")
        for j, (_, label) in enumerate(ATLAS_CURVES):
            mu, sd = np.nanmean(cur[:, j], 0), np.nanstd(cur[:, j], 0)
            (line,) = ax1.plot(grid, mu, label=label)
            ax1.fill_between(grid, mu - sd, mu + sd, color=line.get_color(), alpha=0.2)
        ax1.axvline(0, color="k", lw=0.8)
        ax1.set_xlabel("Zeit relativ zum Höhepunkt (ms)")
        ax1.set_ylabel("Rumpflängen")
        ax1.legend(fontsize=8, loc="upper left")
        ax1.set_title(f"{display.get(c, c.upper())} ({c}) – {len(cur)} Clips am Höhepunkt")
        for xy in figs:
            for a, b in edges:
                ax2.plot(xy[[a, b], 0], xy[[a, b], 1], color="tab:blue", alpha=0.12, lw=1)
        mean_fig = np.nanmean(figs, 0)
        for a, b in edges:
            ax2.plot(mean_fig[[a, b], 0], mean_fig[[a, b], 1], color="tab:red", lw=2.5)
        ax2.set_aspect("equal")
        ax2.set_xlabel("vorne → (Rumpflängen, Blickrichtung)")
        ax2.set_title("Strichfiguren am Höhepunkt (rot: Mittel)")
        fig.tight_layout()
        path = out_dir / f"atlas_{c}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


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
        "window": {
            "window_s": cfg.window_s,
            "n_points": cfg.n_points,
            "n_vel": n_joint_cols() if cfg.velocity else 0,  # Geschwindigkeit der Gelenkspalten
        },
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
    parser.add_argument("--eval", action="store_true", help="Evaluation Person/Session als Test")
    parser.add_argument(
        "--compare", action="store_true", help="Fenster 0,5/0,8 s × Augmentation an/aus prüfen"
    )
    parser.add_argument("--atlas", action="store_true", help="Klassen-Atlas (PNG je Klasse)")
    parser.add_argument("--window", type=float, help=f"Fensterlänge in s (Standard {WINDOW_S})")
    parser.add_argument("--augment", choices=["on", "off"], help="Augmentierung (Standard an)")
    args = parser.parse_args(argv)
    cfg = TrainConfig()
    if args.window:
        cfg.window_s = args.window
    if args.augment:
        cfg.augment = args.augment == "on"
    torch.set_num_threads(cfg.threads)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    start = time.perf_counter()

    config = load_config()
    data_dir = resolve_path(args.data)
    name = output_name(data_dir)
    report_dir = PROJECT_ROOT / "reports" / name
    samples, classes, stats = load_dataset(data_dir, config, cfg.seed)
    k = len(classes)
    print(f"Klassen: {', '.join(classes)} (Zufall: Macro-F1 ≈ {1 / k:.2f})")
    report: dict[str, Any] = {
        "data": args.data,
        "classes": classes,
        "durations": print_durations(stats),
    }
    if args.atlas:
        display = (config.get("display") or {}).get("labels") or {}
        paths = plot_atlas(samples, classes, report_dir, display)
        print(f"Atlas: {len(paths)} PNG → {report_dir}")

    variants = []
    if args.compare:
        variants = [replace(cfg, window_s=w, augment=a) for w in (0.5, 0.8) for a in (True, False)]
    elif args.eval:
        variants = [cfg]
    results = []
    for v in variants:
        res = cross_validate(samples, k, v)
        results.append((v, res))
        print(
            f"{v.name}: Mittel Macro-F1 {res['mean_macro_f1']:.3f}; F1 je Klasse: "
            + ", ".join(f"{c} {x:.2f}" for c, x in zip(classes, res["total"]["f1"], strict=True))
        )
        tag = f"w{v.window_s:.1f}_{'aug' if v.augment else 'noaug'}".replace(".", "")
        plot_confusion(np.array(res["total"]["confusion"]), classes,
                       f"{res['folds'][0]['test'].split()[0]}en, {v.name}: "
                       f"Macro-F1 {res['mean_macro_f1']:.3f}",
                       report_dir / f"confusion_{tag}.png")  # fmt: skip
    report["evaluation"] = [r for _, r in results]

    # Finales Modell: eingestellte Variante (Standard bzw. --window/--augment), ALLE Daten,
    # Epochen aus ihrer Evaluation. Nicht automatisch das höchste Macro-F1: ohne Augmentation
    # war es höher, übersah aber mehr Aktionen (→ idle) – siehe docs/entscheidungen.md
    if results:
        top_cfg, top = max(results, key=lambda vr: vr[1]["mean_macro_f1"])
        print(f"\nHöchstes Macro-F1: {top_cfg.name} ({top['mean_macro_f1']:.3f})")
        best = next((r for v, r in results if v == cfg), top)
        cfg = next((v for v, _ in results if v == cfg), top_cfg)
        epochs = max(5, round(float(np.mean(best["best_epochs"]))))
        print(f"Finales Modell: {cfg.name} (Macro-F1 {best['mean_macro_f1']:.3f})")
    else:
        best, epochs = None, cfg.max_epochs // 2
    model, mean, std, info = fit(samples, None, k, cfg, epochs)
    print(
        f"Finales Modell: alle {len(samples)} Clips, {epochs} Epochen, {n_params(model)} Parameter"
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
            "trained_on": "alle Daten",
            "evaluation": {k_: best[k_] for k_ in ("config", "mean_macro_f1", "folds")}
            if best
            else None,
            "train": info,
        },
    )
    if best:
        plot_confusion(np.array(best["total"]["confusion"]), classes,
                       f"Finales Modell ({cfg.name}): Macro-F1 {best['mean_macro_f1']:.3f}",
                       report_dir / "confusion_best.png")  # fmt: skip
    report["final"] = {"config": asdict(cfg), "train": info}
    report["runtime_s"] = round(time.perf_counter() - start, 1)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    print(f"\nModell → {model_dir}\nBericht → {report_dir}\nLaufzeit {report['runtime_s']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
