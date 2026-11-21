"""Erzeugt eine synthetische ``poseDetector``-Aufnahme (SignalHub-Pickle) für Replay ohne Kamera.

Ablauf (30 FPS, Person im Profil): 3 s ruhig stehen (Kalibrierung), kurz vorlehnen (Klick),
lang zurücklehnen (Halten), Schlag, Sprung, Tritt (Gating), umdrehen (Blickrichtung wechselt),
kurz vorlehnen, 4 s Abwesenheit (Neukalibrierung), stehen, kurz zurücklehnen.

    uv run python scripts/make_synthetic_recording.py [--out record/synthetic.pickle]
    uv run python main.py --mode replay --recorder.file record/synthetic.pickle

Mit ``--dataset`` stattdessen synthetische Clips für das Training (Teil 2, nie nach data/):

    uv run python scripts/make_synthetic_recording.py --dataset data_synth
    uv run python -m posefighter.dataset_index --raw data_synth/raw
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

from posefighter.core.pose_estimator import PoseFrame, classify_status
from posefighter.core.synthetic import DEMO_SEGMENTS, Segment, frames, make_dataset
from posefighter.paths import PROJECT_ROOT, resolve_path

# Recorder/Replay speichern unter camelCase(camelCase("Pose Detector")) = "posedetector"
LEDGER_KEY = "posedetector"
SIZE = (1280, 720)


def build(segments: list[Segment], fps: float = 30.0, t0_ns: int = 10**12) -> list[dict]:
    entries = [{"pose": None, "pose_status": "none", "pose_info": {"model": "synthetic"}}]
    dt = int(1e9 / fps)
    for i, (kind, lm) in enumerate(frames(segments, fps)):
        ts = t0_ns + i * dt
        if lm is None:
            pose = PoseFrame.invalid(ts, i, SIZE)
        else:
            pose = PoseFrame(lm, np.zeros((33, 3), np.float32), True, ts, i, 0.0, SIZE, 1)
        status, missing = classify_status(pose)
        entries.append(
            {
                "pose": pose.to_dict(),
                "pose_status": status,
                "pose_info": {
                    "model": "synthetic",
                    "missing": missing,
                    "num_poses": pose.num_poses,
                    "inference_ms": 0.0,
                    "stage_ms": 0.0,
                    "segment": kind,
                },
            }
        )
    entries.append({})  # Ergebnis von stop()
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "record" / "synthetic.pickle")
    parser.add_argument(
        "--stand",
        type=float,
        default=0.0,
        help="statt des Demo-Ablaufs N Sekunden ruhig stehen (z. B. für --app collect)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="stattdessen Clips nach DATASET/raw (3 Personen; basis, frei, sequenz)",
    )
    args = parser.parse_args()
    if args.dataset:
        root = resolve_path(args.dataset)
        if root.resolve() == (PROJECT_ROOT / "data").resolve():
            parser.error("synthetische Clips nie nach data/ schreiben")
        if (root / "raw").exists():
            shutil.rmtree(root / "raw")
        paths = make_dataset(root / "raw")
        print(f"{len(paths)} synthetische Clips → {root / 'raw'}")
        return 0
    segments = [Segment("stand", args.stand)] if args.stand > 0 else DEMO_SEGMENTS
    entries = build(segments)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        pickle.dump({LEDGER_KEY: entries}, f)
    print(f"{len(entries) - 2} Frames ({(len(entries) - 2) / 30:.1f} s) → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
