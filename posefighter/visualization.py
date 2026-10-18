"""CLI: Plots pro Klasse, Datensatzstatistik und Laufsteuerungs-Analyse → reports/figures/.

    uv run python -m posefighter.visualization [--participant P01] [--status accepted]

Erzeugt (matplotlib, Agg – läuft ohne Fenster):
1. ``class_<label>_timeseries.png`` – Zeitverläufe der relevanten Gelenke, am Onset (sonst Cue)
   ausgerichtet, Mittelwert ± Standardabweichung je Variante, Einzelverläufe dünn.
2. ``class_<label>_montage.png`` – Strichmännchen an Onset, Peak und Offset.
3. ``dataset_stats.png`` – Clips pro Klasse × Person, Dauern, FPS, Visibility, Ablehnungen.
4. ``locomotion_offsets.png`` – max. Kopfversatz je Clip und Klasse (beide Referenzen) mit
   Schwellen: Würden Angriffe ungewollt eine Neigung auslösen?
5. ``locomotion_lean.png`` – Trefferquote Klick/Halten gegen das Soll je Variante und
   Histogramm der Neigedauern (zum Einstellen von enter/exit/hold_after_s).
6. ``locomotion_false_triggers.png`` – Fehlauslösungen (Klicks/Halten) in Nicht-Neige-Clips.
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from posefighter.config import cfg_get, load_config
from posefighter.core.annotations import load_annotations
from posefighter.core.clip_io import Clip, load_clip
from posefighter.core.landmarks import EDGES, NAMES
from posefighter.core.locomotion import HeadLeanController, LocomotionConfig
from posefighter.core.normalization import normalize_sequence
from posefighter.core.segmentation import (
    SegmentationConfig,
    clip_scale,
    cue_windows,
    segment_window,
)
from posefighter.dataset_index import scan
from posefighter.paths import resolve_path

log = logging.getLogger(__name__)

# Okabe-Ito (farbenblindfreundlich)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
GRID = np.arange(-1.0, 2.0 + 1e-9, 1 / 30)  # Zeitachse relativ zur Ausrichtung (s)
NON_LEAN = ["idle", "punch", "kick", "jump", "crouch", "block", "special"]


@dataclass
class Record:
    """Ein Clip mit Merkmalen und Ausrichtung (Onset/Peak/Offset)."""

    path: Path
    clip: Clip
    feats: dict[str, np.ndarray]
    align: int  # Frame, an dem ausgerichtet wird (Onset, sonst Cue)
    onset: int = -1
    peak: int = -1
    offset: int = -1
    source: str = "cue"  # annotation | auto | cue
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.clip.meta.get("label", "")

    @property
    def variant(self) -> str:
        return self.clip.meta.get("variant") or "–"


def load_records(
    raw_dir: Path,
    cfg: dict[str, Any],
    participant: str | None = None,
    status: str = "ok",
    annotations_path: Path | None = None,
) -> list[Record]:
    """Lädt alle Einzelclips (Modus ``clip``) inkl. Merkmalen und Ausrichtung."""
    anns = load_annotations(annotations_path)
    seg_cfg = SegmentationConfig.from_config(cfg)
    mirror = bool(cfg_get(cfg, "camera.mirror", True))
    records = []
    for path in sorted(Path(raw_dir).rglob("*.npz")):
        try:
            clip = load_clip(path)
        except (ValueError, OSError, KeyError) as exc:
            log.warning("Übersprungen: %s (%s)", path.name, exc)
            continue
        meta = clip.meta
        if meta.get("mode") != "clip" or len(clip) < 5:
            continue
        if participant and meta.get("participant") != participant:
            continue
        ann = anns.get((meta["clip_id"], -1))
        if status == "accepted":
            if ann is None or ann.status != "accepted":
                continue
        elif status == "ok" and meta.get("status") != "ok":
            continue
        if ann is not None and ann.status == "rejected":
            continue
        cal = meta.get("calibration") or {}
        feats = normalize_sequence(
            clip.lm_img,
            clip.t_ms,
            meta.get("image_size") or [1280, 720],
            scale=clip_scale(clip),
            standing_hip_y=cal.get("hip_y"),
            joints=list(range(33)),
            mirror=mirror,
        )
        for ref in ("hip", "shoulder"):  # persönliche Baseline abziehen (wie live)
            base = cal.get(f"head_baseline_{ref}")
            if base is None:
                cue = max(1, int(meta.get("cue_frame") or 10))
                base = float(np.nanmedian(feats[f"head_offset_{ref}"][:cue]))
            feats[f"d_{ref}"] = feats[f"head_offset_{ref}"] - base
        (win,) = cue_windows(clip)
        energy, seg = segment_window(clip, win, seg_cfg)
        feats["energy"] = energy
        rec = Record(path, clip, feats, align=max(0, int(meta.get("cue_frame") or 0)))
        if ann is not None and ann.onset_frame >= 0:
            rec.onset, rec.offset, rec.source = (
                ann.onset_frame,
                max(ann.offset_frame, ann.onset_frame),
                "annotation",
            )
        elif seg is not None:
            rec.onset, rec.offset, rec.source = seg.onset, seg.offset, "auto"
        if rec.onset >= 0:
            rec.align = rec.onset
            hi = max(rec.offset, rec.onset) + 1
            rec.peak = rec.onset + int(np.argmax(energy[rec.onset : hi]))
        records.append(rec)
    return records


# ------------------------------------------------------------------------------------------
# 1 + 2: pro Klasse
# ------------------------------------------------------------------------------------------


def class_signals(label: str, cfg: dict[str, Any]) -> list[tuple[str, Any]]:
    """(Titel, Extraktor) der für eine Klasse relevanten Zeitreihen."""
    joints = SegmentationConfig.from_config(cfg).joints_for(label)
    out: list[tuple[str, Any]] = []
    for j in joints:
        if j == "root":
            out.append(("Hüfthöhe [L]", lambda f: f["root_height"]))
            out.append(("Hüfte v_y [L/s]", lambda f: f["root_vel"][:, 1]))
        elif j == "head":
            out.append(("Kopfversatz hip [L]", lambda f: f["d_hip"]))
            out.append(("Kopfversatz shoulder [L]", lambda f: f["d_shoulder"]))
        else:
            name = NAMES[int(j)]
            out.append((f"{name} x [L]", lambda f, j=int(j): f["joints_norm"][:, j, 0]))
            out.append((f"{name} y [L]", lambda f, j=int(j): f["joints_norm"][:, j, 1]))
    return out[:8]


def _resample(rec: Record, signal: np.ndarray) -> np.ndarray:
    t = (rec.clip.t_ms - rec.clip.t_ms[rec.align]) / 1000.0
    ok = np.isfinite(signal)
    if ok.sum() < 2:
        return np.full_like(GRID, np.nan)
    return np.interp(GRID, t[ok], signal[ok], left=np.nan, right=np.nan)


def plot_class_timeseries(records: list[Record], label: str, cfg: dict, out: Path) -> Path | None:
    recs = [r for r in records if r.label == label]
    signals = class_signals(label, cfg)
    if not recs or not signals:
        return None
    variants = sorted({r.variant for r in recs})
    cols = 2
    rows = int(np.ceil(len(signals) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.6 * rows), sharex=True, squeeze=False)
    for ax, (title, fn) in zip(axes.flat, signals, strict=False):
        for vi, variant in enumerate(variants):
            color = PALETTE[vi % len(PALETTE)]
            curves = np.array([_resample(r, fn(r.feats)) for r in recs if r.variant == variant])
            for c in curves:
                ax.plot(GRID, c, color=color, lw=0.6, alpha=0.25)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean, std = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
            few = np.isfinite(curves).sum(axis=0) < min(3, len(curves))  # Ränder: zu wenige Clips
            mean[few], std[few] = np.nan, np.nan
            ax.plot(GRID, mean, color=color, lw=2.2, label=f"{variant} (n={len(curves)})")
            ax.fill_between(GRID, mean - std, mean + std, color=color, alpha=0.18, lw=0)
        ax.axvline(0, color="#444444", lw=1, ls="--")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(alpha=0.25)
    for ax in axes.flat[len(signals) :]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Zeit relativ zum Onset [s] (gestrichelt; ohne Onset: Cue)")
    sources = {s: sum(r.source == s for r in recs) for s in ("annotation", "auto", "cue")}
    fig.suptitle(f"{label}: Zeitverläufe (Ausrichtung: {sources})", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    path = out / f"class_{label}_timeseries.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _draw_stick(ax, joints: np.ndarray, color: str, lw: float, alpha: float) -> None:
    """Strichmännchen aus ``joints_norm`` [33, 2]; x gespiegelt (Sicht wie im Spiegel)."""
    for a, b in EDGES:
        pa, pb = joints[a], joints[b]
        if np.isfinite(pa).all() and np.isfinite(pb).all():
            ax.plot(
                [-pa[0], -pb[0]],
                [pa[1], pb[1]],
                color=color,
                lw=lw,
                alpha=alpha,
                solid_capstyle="round",
            )


def plot_class_montage(records: list[Record], label: str, out: Path) -> Path | None:
    recs = [r for r in records if r.label == label and r.onset >= 0]
    if not recs:
        return None
    phases = (("Onset", "onset"), ("Peak", "peak"), ("Offset", "offset"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharex=True, sharey=True)
    for ax, (title, attr) in zip(axes, phases, strict=True):
        poses = np.array([r.feats["joints_norm"][getattr(r, attr)] for r in recs])
        for p in poses[:40]:
            _draw_stick(ax, p, PALETTE[0], 0.8, 0.15)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _draw_stick(ax, np.nanmean(poses, axis=0), PALETTE[3], 2.8, 1.0)
        ax.set_title(f"{title} (n={len(poses)})", fontsize=11)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-3.6, 2.4)
    axes[0].set_ylabel("Rumpflängen (Hüfte = 0)")
    fig.suptitle(
        f"{label}: Haltung an Onset, Peak, Offset (rot = Mittel)", fontsize=12, x=0.01, ha="left"
    )
    fig.tight_layout()
    path = out / f"class_{label}_montage.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------------------
# 3: Datensatzstatistik
# ------------------------------------------------------------------------------------------


def plot_dataset_stats(
    raw_dir: Path, out: Path, annotations_path: Path | None = None
) -> Path | None:
    df = scan(raw_dir, annotations_path)
    if df.empty:
        return None
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    ok = df[df["status"] == "ok"]
    ax = axes[0, 0]
    table = ok.pivot_table(
        index="label", columns="participant", values="clip_id", aggfunc="count", fill_value=0
    )
    if not table.empty:
        im = ax.imshow(table.values, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(table.columns)), table.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(table.index)), table.index)
        for (i, j), v in np.ndenumerate(table.values):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > table.values.max() * 0.6 else "black")  # fmt: skip
        fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Gültige Clips pro Klasse × Person", loc="left")

    ax = axes[0, 1]
    for i, (label, grp) in enumerate(df.groupby("label")):
        ax.hist(grp["duration_s"], bins=20, alpha=0.6, color=PALETTE[i % len(PALETTE)], label=label)
    ax.set_title("Clipdauern [s]", loc="left")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[0, 2]
    ax.hist(df["fps"], bins=30, color=PALETTE[0])
    ax.axvline(25, color=PALETTE[3], ls="--", lw=1, label="Ziel 25 FPS")
    ax.set_title("Gemessene FPS pro Clip", loc="left")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    ax.hist(df["mean_key_visibility"], bins=np.linspace(0, 1, 41), color=PALETTE[2])
    ax.set_xlim(0, 1)
    ax.set_title("Mittlere Visibility der KEY_JOINTS", loc="left")

    ax = axes[1, 1]
    grouped = df.assign(rejected=df["status"] != "ok").groupby("label")["rejected"]
    rej = grouped.mean().sort_values()
    bars = ax.barh(rej.index, 100 * rej.values, color=PALETTE[3])
    ax.bar_label(
        bars, [f"{100 * v:.0f} % (n={grouped.size()[k]})" for k, v in rej.items()], padding=3
    )
    ax.set_title("Anteil auto_rejected [%]", loc="left")
    ax.set_xlim(0, 100)

    ax = axes[1, 2]
    counts = df["review_status"].value_counts()
    ax.bar(counts.index, counts.values, color=[PALETTE[i] for i in range(len(counts))])
    ax.set_title("Review-Status", loc="left")
    for a in axes.flat:
        a.grid(alpha=0.2)
    fig.suptitle(
        f"Datensatz: {len(df)} Clips, {df['participant'].nunique()} Personen",
        fontsize=13,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    path = out / "dataset_stats.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------------------
# 4–6: Laufsteuerung (offline mit den aktuellen Schwellen nachgerechnet)
# ------------------------------------------------------------------------------------------


def simulate(rec: Record, ref: str, loco_cfg: dict[str, Any]) -> dict[str, Any]:
    """Laufsteuerung über einen Clip nachrechnen (gleicher Automat wie live)."""
    ctrl = HeadLeanController(LocomotionConfig.from_dict(loco_cfg, reference=ref))
    ctrl.set_baseline(0.0, 0.0)  # Baseline ist in d_<ref> schon abgezogen
    f, t_s = rec.feats, rec.clip.t_ms / 1000.0
    taps, hold_dir, hold_s, above_s, max_abs = [], 0, 0.0, 0.0, 0.0
    enter = ctrl.cfg.enter_threshold
    for i in range(len(t_s)):
        out = ctrl.update(
            float(t_s[i]),
            float(f[f"d_{ref}"][i]),
            pose_ok=bool(rec.clip.valid[i]),
            calibrated=True,
            ankle_lift=float(np.nan_to_num(f["ankle_lift"][i])),
            root_vel_y=float(np.nan_to_num(f["root_vel"][i, 1])),
        )
        dt = float(t_s[i] - t_s[i - 1]) if i else 0.0
        if out.move_tap:
            taps.append(out.move_tap)
        if out.move_hold and not ctrl.cfg.early_press:
            hold_dir, hold_s = out.move_hold, hold_s + dt
        if np.isfinite(out.offset):
            max_abs = max(max_abs, abs(out.offset))
            above_s += dt if abs(out.offset) > enter else 0.0
    return {
        "taps": taps,
        "hold_dir": hold_dir,
        "hold_s": hold_s,
        "above_s": above_s,
        "max_abs": max_abs,
    }


def plot_locomotion(records: list[Record], cfg: dict[str, Any], out: Path) -> list[Path]:
    loco_cfg = dict(cfg_get(cfg, "locomotion", {}))
    enter = float(loco_cfg.get("enter_threshold", 0.3))
    exit_ = float(loco_cfg.get("exit_threshold", 0.18))
    hold_after = float(loco_cfg.get("hold_after_s", 0.3))
    refs = ("hip", "shoulder")
    sims = {ref: [(r, simulate(r, ref, loco_cfg)) for r in records] for ref in refs}
    paths = []

    # 4: max. |d| je Klasse
    labels = [lab for lab in [*NON_LEAN, "lean"] if any(r.label == lab for r in records)]
    if labels:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        rng = np.random.default_rng(0)
        for ax, ref in zip(axes, refs, strict=True):
            for i, lab in enumerate(labels):
                vals = [s["max_abs"] for r, s in sims[ref] if r.label == lab]
                color = PALETTE[1] if lab == "lean" else PALETTE[0]
                ax.scatter(
                    i + rng.uniform(-0.18, 0.18, len(vals)), vals, s=18, color=color, alpha=0.7
                )
                if vals:
                    ax.plot([i - 0.3, i + 0.3], [np.median(vals)] * 2, color="#222222", lw=2)
            ax.axhline(enter, color=PALETTE[3], ls="--", lw=1.5, label=f"enter {enter:.2f}")
            ax.axhline(exit_, color="#777777", ls=":", lw=1.5, label=f"exit {exit_:.2f}")
            ax.set_xticks(range(len(labels)), labels)
            ax.set_title(f"Referenz {ref}: max. |d| pro Clip (geglättet)", loc="left")
            ax.grid(alpha=0.2)
        axes[0].set_ylabel("Kopfversatz minus Baseline [Rumpflängen]")
        axes[0].legend(frameon=False)
        fig.suptitle(
            "Würden Nicht-Neige-Bewegungen die Schwelle überschreiten? (orange = lean)",
            x=0.01,
            ha="left",
        )
        fig.tight_layout()
        paths.append(out / "locomotion_offsets.png")
        fig.savefig(paths[-1], dpi=110)
        plt.close(fig)

    # 5: Neige-Clips – Trefferquote und Neigedauer
    lean = [r for r in records if r.label == "lean"]
    if lean:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        variants = sorted({r.variant for r in lean})
        width = 0.38
        for k, ref in enumerate(refs):
            rates, ns = [], []
            for v in variants:
                res = [(r, s) for r, s in sims[ref] if r.label == "lean" and r.variant == v]
                hits = sum(_lean_hit(r, s) for r, s in res)
                rates.append(100 * hits / max(len(res), 1))
                ns.append(len(res))
            x = np.arange(len(variants)) + (k - 0.5) * width
            bars = axes[0].bar(x, rates, width, color=PALETTE[k], label=ref)
            axes[0].bar_label(bars, [f"{r:.0f}%" for r in rates], fontsize=8, padding=2)
        axes[0].set_xlabel(f"Variante (n = {ns} Clips je Variante)")
        axes[0].set_xticks(range(len(variants)), variants)
        axes[0].set_ylim(0, 105)
        axes[0].set_ylabel("richtig erkannt [%]")
        axes[0].set_title("Klick/Halten gegen das Soll (je Variante)", loc="left")
        axes[0].legend(frameon=False)
        for k, typ in enumerate(("tap", "hold")):
            vals = [
                s["above_s"]
                for r, s in sims["hip"]
                if r.label == "lean" and r.clip.meta.get("lean_type") == typ
            ]
            axes[1].hist(
                vals, bins=np.arange(0, 3.01, 0.1), alpha=0.6, color=PALETTE[k + 1], label=typ
            )
        axes[1].axvline(
            hold_after, color=PALETTE[3], ls="--", label=f"hold_after_s {hold_after:.2f}"
        )
        axes[1].set_xlabel("Zeit über enter [s] (Referenz hip)")
        axes[1].set_title("Neigedauer: kurz vs. gehalten", loc="left")
        axes[1].legend(frameon=False)
        for a in axes:
            a.grid(alpha=0.2)
        fig.tight_layout()
        paths.append(out / "locomotion_lean.png")
        fig.savefig(paths[-1], dpi=110)
        plt.close(fig)

    # 6: Fehlauslösungen in Nicht-Neige-Clips
    others = [lab for lab in NON_LEAN if any(r.label == lab for r in records)]
    if others:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        width = 0.38
        for k, ref in enumerate(refs):
            rates, labels_txt = [], []
            for lab in others:
                res = [s for r, s in sims[ref] if r.label == lab]
                false = sum(1 for s in res if s["taps"] or s["hold_s"] > 0)
                rates.append(100 * false / max(len(res), 1))
                labels_txt.append(f"{false}/{len(res)}")
            x = np.arange(len(others)) + (k - 0.5) * width
            bars = ax.bar(
                x, np.maximum(rates, 0.6), width, color=PALETTE[k], label=ref
            )  # 0 % sichtbar
            ax.bar_label(bars, labels_txt, fontsize=8, padding=2)
        ax.set_xticks(range(len(others)), others)
        ax.set_ylabel("Clips mit Klick/Halten [%]")
        ax.set_ylim(0, 105)
        ax.set_title(
            "Fehlauslösungen der Laufsteuerung (mit Gating, aktuelle Schwellen)", loc="left"
        )
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        paths.append(out / "locomotion_false_triggers.png")
        fig.savefig(paths[-1], dpi=110)
        plt.close(fig)
    return paths


def _lean_hit(rec: Record, sim: dict[str, Any]) -> bool:
    """Soll erfüllt? tap: genau ein Klick in Richtung, kein Halten; hold: Halten in Richtung."""
    want = 1 if rec.clip.meta.get("lean_dir") == "right" else -1
    if rec.clip.meta.get("lean_type") == "hold":
        return sim["hold_dir"] == want and sim["hold_s"] > 0.3
    return sim["taps"] == [want] and sim["hold_s"] == 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--participant", help="nur diese Person")
    parser.add_argument(
        "--status",
        choices=["ok", "accepted", "all"],
        default="ok",
        help="ok = automatisch geprüft, accepted = im Review angenommen",
    )
    parser.add_argument("--raw", default=None, help="Rohdatenordner (Standard: collect.out_dir)")
    parser.add_argument("--annotations", default=None)
    parser.add_argument("--out", default="reports/figures")
    args = parser.parse_args(argv)

    cfg = load_config()
    raw = resolve_path(args.raw or cfg_get(cfg, "collect.out_dir", "data/raw"))
    ann = resolve_path(args.annotations) if args.annotations else None
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = load_records(raw, cfg, args.participant, args.status, ann)
    print(f"{len(records)} Clips geladen aus {raw}")
    written: list[Path | None] = [plot_dataset_stats(raw, out, ann)]
    for label in cfg.get("labels") or []:
        written.append(plot_class_timeseries(records, label, cfg, out))
        written.append(plot_class_montage(records, label, out))
    written.extend(plot_locomotion(records, cfg, out))
    for p in written:
        if p:
            print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
