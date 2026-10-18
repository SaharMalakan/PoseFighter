"""CLI: ``data/manifest.csv`` aus allen Clips neu erzeugen und eine Übersicht ausgeben.

uv run python -m posefighter.dataset_index [--raw data/raw] [--out data/manifest.csv]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from posefighter.core.annotations import load_annotations, review_status
from posefighter.core.clip_io import load_meta, n_frames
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


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--raw", default="data/raw", help="Ordner mit den Rohdaten")
    parser.add_argument("--out", default=None, help="Zieldatei (Standard: <raw>/../manifest.csv)")
    args = parser.parse_args(argv)
    raw = resolve_path(args.raw)
    out = resolve_path(args.out) if args.out else raw.parent / "manifest.csv"
    df = build_manifest(raw, out)
    print(summary(df))
    print(f"\nManifest geschrieben: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
