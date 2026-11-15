"""CLI: ``data/manifest.csv`` aus allen Clips neu erzeugen und eine Übersicht ausgeben.

uv run python -m posefighter.dataset_index [--raw data/raw] [--out data/manifest.csv]
uv run python -m posefighter.dataset_index --suspicious   # nur auffällige → data/suspicious.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from posefighter.config import load_config
from posefighter.core.annotations import load_annotations, review_status
from posefighter.core.clip_io import load_clip, load_meta, n_frames
from posefighter.core.segmentation import SegmentationConfig, cue_windows, segment_window
from posefighter.paths import PROJECT_ROOT, resolve_path

log = logging.getLogger(__name__)

COLUMNS = [
    "path",
    "clip_id",
    "participant",
    "session_id",
    "mode",
    "label",
    "variant",
    "n_frames",
    "duration_s",
    "fps",
    "valid_ratio",
    "mean_key_visibility",
    "status",
    "review_status",
]


def scan(raw_dir: Path, annotations_path: Path | None = None) -> pd.DataFrame:
    """Liest die Metadaten aller ``*.npz`` unter ``raw_dir`` (Arrays werden nicht geladen)."""
    anns = load_annotations(annotations_path)
    rows = []
    for path in sorted(Path(raw_dir).rglob("*.npz")):
        try:
            meta = load_meta(path)
        except (ValueError, OSError, KeyError) as exc:
            log.warning("Übersprungen: %s (%s)", path, exc)
            continue
        q = meta.get("quality", {})
        try:
            rel = path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            rel = str(path)
        rows.append(
            {
                "path": rel,
                "clip_id": meta.get("clip_id"),
                "participant": meta.get("participant"),
                "session_id": meta.get("session_id"),
                "mode": meta.get("mode"),
                "label": meta.get("label"),
                "variant": meta.get("variant") or "",
                "n_frames": n_frames(path),
                "duration_s": round(float(meta.get("duration_recorded_s", 0.0)), 3),
                "fps": round(float(meta.get("fps_measured", 0.0)), 2),
                "valid_ratio": round(float(q.get("valid_ratio", 0.0)), 3),
                "mean_key_visibility": round(float(q.get("mean_key_visibility", 0.0)), 3),
                "status": meta.get("status"),
                "review_status": review_status(anns, meta.get("clip_id", "")),
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def build_manifest(
    raw_dir: Path | None = None, out: Path | None = None, annotations_path: Path | None = None
) -> pd.DataFrame:
    """Erzeugt ``manifest.csv`` neu (Standard: neben dem Rohdatenordner) und gibt sie zurück."""
    raw_dir = resolve_path(raw_dir or "data/raw")
    out = resolve_path(out) if out else raw_dir.parent / "manifest.csv"
    df = scan(raw_dir, annotations_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    return df


def summary(df: pd.DataFrame) -> str:
    """Konsolenübersicht: Clips pro Klasse × Person, abgelehnte Clips, mittlere FPS."""
    if df.empty:
        return "Keine Clips gefunden."
    lines = [
        f"{len(df)} Clips, {df['participant'].nunique()} Personen, "
        f"{df['session_id'].nunique()} Sessions"
    ]
    ok = df[df["status"] == "ok"]
    pivot = pd.crosstab(ok["label"], ok["participant"], margins=True, margins_name="Summe")
    lines += ["", "Gültige Clips (status ok) pro Klasse × Person:", pivot.to_string()]
    rejected = df[df["status"] != "ok"]
    lines += ["", f"Automatisch abgelehnt: {len(rejected)}"]
    if not rejected.empty:
        lines.append(rejected.groupby("label").size().to_string())
    reviewed = df["review_status"].value_counts().to_dict()
    lines += ["", f"Review-Status: {reviewed}", f"Mittlere FPS: {df['fps'].mean():.1f}"]
    return "\n".join(lines)


# Sichtbarkeitsgruppe, auf die es bei der Klasse ankommt (sonst nur das Gesamtmittel)
VIS_PART = {"punch": "hands", "block": "hands", "special": "hands", "kick": "feet"}


def suspicious(
    raw_dir: Path,
    seg_cfg: SegmentationConfig,
    annotations_path: Path | None = None,
    min_vis: float = 0.6,
    dur_factor: float = 2.0,
    min_per_label: int = 5,
) -> pd.DataFrame:
    """Auffällige Review-Einheiten (Clip bzw. Cue) unter den automatisch gültigen Clips.

    Gründe: kein automatischer Onset; aktive Dauer mehr als ``dur_factor``-fach vom Median der
    Klasse entfernt (erst ab ``min_per_label`` Einheiten); Sichtbarkeit unter ``min_vis``
    (knapp über der Ablehnungsschwelle 0,5)."""
    anns = load_annotations(annotations_path)
    rows = []
    for path in sorted(Path(raw_dir).rglob("*.npz")):
        try:
            clip = load_clip(path)
        except (ValueError, OSError, KeyError) as exc:
            log.warning("Übersprungen: %s (%s)", path, exc)
            continue
        meta = clip.meta
        if meta.get("status") != "ok":
            continue
        q = meta.get("quality", {})
        for win in cue_windows(clip):
            _, seg = segment_window(clip, win, seg_cfg)
            needs_seg = win.label != "idle" and meta.get("mode") != "free" and win.cue_frame >= 0
            part = q.get(f"{VIS_PART.get(win.label, '')}_visibility", 1.0)
            ann = anns.get((meta.get("clip_id", ""), win.cue_index))
            rows.append(
                {
                    "path": path.as_posix(),
                    "clip_id": meta.get("clip_id"),
                    "cue_index": win.cue_index,
                    "participant": meta.get("participant"),
                    "label": win.label,
                    "no_onset": needs_seg and seg is None,
                    "duration_s": (clip.t_ms[seg.offset] - clip.t_ms[seg.onset]) / 1000.0
                    if seg
                    else np.nan,
                    "visibility": round(min(q.get("mean_key_visibility", 1.0), part), 3),
                    "review_status": ann.status if ann else "pending",
                }
            )
    cols = ["path", "clip_id", "cue_index", "participant", "label", "reason", "duration_s",
            "visibility", "review_status"]  # fmt: skip
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    by_label = df.groupby("label")["duration_s"]
    med, count = by_label.transform("median"), by_label.transform("count")
    odd = (count >= min_per_label) & (
        (df["duration_s"] > dur_factor * med) | (df["duration_s"] < med / dur_factor)
    )
    reasons = [
        ", ".join(
            r
            for r, hit in (
                ("kein Onset", no_on),
                (f"Dauer untypisch (Median {m:.2f} s)", o),
                ("schlechte Sichtbarkeit", v < min_vis),
            )
            if hit
        )
        for no_on, o, m, v in zip(df["no_onset"], odd, med, df["visibility"], strict=True)
    ]
    df["reason"] = reasons
    df["duration_s"] = df["duration_s"].round(2)
    return df.loc[df["reason"] != "", cols].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--raw", default="data/raw", help="Ordner mit den Rohdaten")
    parser.add_argument("--out", default=None, help="Zieldatei (Standard: <raw>/../manifest.csv)")
    parser.add_argument(
        "--suspicious",
        action="store_true",
        help="nur auffällige Clips/Cues auflisten → <raw>/../suspicious.csv (für review --list)",
    )
    args = parser.parse_args(argv)
    raw = resolve_path(args.raw)
    if args.suspicious:
        out = resolve_path(args.out) if args.out else raw.parent / "suspicious.csv"
        df = suspicious(raw, SegmentationConfig.from_config(load_config()))
        df.to_csv(out, index=False, encoding="utf-8")
        print(df.drop(columns="path").to_string(index=False) if len(df) else "Nichts auffällig.")
        print(f"\n{len(df)} auffällig → {out}")
        print(f"Ansehen: uv run python -m posefighter.review --list {out}")
        return 0
    out = resolve_path(args.out) if args.out else raw.parent / "manifest.csv"
    df = build_manifest(raw, out)
    print(summary(df))
    print(f"\nManifest geschrieben: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
