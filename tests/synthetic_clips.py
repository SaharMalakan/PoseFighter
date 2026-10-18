"""Synthetische Clips (wie vom DataCollector gespeichert) für Segmentierungs-/Review-Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from posefighter.core.clip_io import Clip, save_clip
from posefighter.core.synthetic import Segment, frames

FPS = 30.0
SIZE = [1280, 720]


def make_clip(
    action: str, pre_s: float = 1.0, act_s: float = 0.5, post_s: float = 1.0, direction: int = 1
) -> Clip:
    """Stehen – Aktion – Stehen; ``cue_frame`` am Ende des Pre-Rolls (wie GO im Collector)."""
    segs = [
        Segment("stand", pre_s),
        Segment(action, act_s, direction=direction),
        Segment("stand", post_s),
    ]
    lms = [lm for _, lm in frames(segs, FPS, seed=1)]
    n = len(lms)
    lm_img = np.stack(lms).astype(np.float32)
    label = {"lean": "lean", "punch": "punch", "jump": "jump", "kick": "kick"}.get(action, action)
    return Clip(
        lm_img=lm_img,
        lm_world=np.zeros((n, 33, 3), np.float32),
        t_ms=np.arange(n) * 1000.0 / FPS,
        valid=np.ones(n, bool),
        meta={
            "clip_id": f"P98_s_0000_{label}",
            "participant": "P98",
            "session_id": "s",
            "mode": "clip",
            "label": label,
            "variant": None,
            "cue_frame": round(pre_s * FPS),
            "image_size": SIZE,
            "fps_measured": FPS,
            "status": "ok",
            "calibration": {"torso_len": 0.28, "hip_y": 0.56},
        },
    )


def write_clip(raw: Path, clip: Clip, idx: int) -> Path:
    clip.meta["clip_id"] = clip.meta["clip_id"].replace("_0000_", f"_{idx:04d}_")
    path = raw / "P98" / "s" / f"{clip.meta['clip_id']}.npz"
    save_clip(path, clip)
    return path
