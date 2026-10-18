"""MediaPipe-Pose-Landmarker (Tasks-API, ``RunningMode.VIDEO``) → :class:`PoseFrame`.

Die Inferenz läuft auf dem **ungespiegelten** Originalbild, herunterskaliert auf
``inference_width`` (die Landmarks sind normiert und gelten damit für das Originalbild).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

os.environ.setdefault("GLOG_minloglevel", "2")  # MediaPipe-Logs auf stderr reduzieren

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from posefighter.core.landmarks import (
    FEET,
    KEY_JOINTS,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NUM_LANDMARKS,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    VIS,
)
from posefighter.core.person_select import PersonSelector
from posefighter.paths import resolve_path

log = logging.getLogger(__name__)

MODEL_NAMES = ("lite", "full", "heavy")


@dataclass
class PoseFrame:
    """Pose der spielenden Person in einem Kamerabild.

    ``lm_img``: ``float32[33, 5]`` – x, y (normiert auf das ungespiegelte Originalbild), z,
    visibility, presence. ``lm_world``: ``float32[33, 3]`` in Metern, Ursprung Hüftmitte.
    Ohne Person sind beide Arrays NaN und ``valid`` ist ``False``.
    """

    lm_img: np.ndarray
    lm_world: np.ndarray
    valid: bool
    ts_ns: int
    frame_idx: int
    inference_ms: float
    image_size: tuple[int, int]  # (W, H) des Originalbilds
    num_poses: int = 0  # Anzahl erkannter Personen vor der Auswahl

    @classmethod
    def invalid(
        cls,
        ts_ns: int,
        frame_idx: int,
        image_size: tuple[int, int],
        inference_ms: float = 0.0,
        num_poses: int = 0,
    ) -> PoseFrame:
        return cls(
            lm_img=np.full((NUM_LANDMARKS, 5), np.nan, np.float32),
            lm_world=np.full((NUM_LANDMARKS, 3), np.nan, np.float32),
            valid=False,
            ts_ns=int(ts_ns),
            frame_idx=int(frame_idx),
            inference_ms=float(inference_ms),
            image_size=(int(image_size[0]), int(image_size[1])),
            num_poses=int(num_poses),
        )

    def to_dict(self) -> dict[str, Any]:
        """Als Dict (Arrays bleiben numpy) – für SignalHub-Signale und den Recorder."""
        return {
            "lm_img": self.lm_img,
            "lm_world": self.lm_world,
            "valid": bool(self.valid),
            "ts_ns": int(self.ts_ns),
            "frame_idx": int(self.frame_idx),
            "inference_ms": float(self.inference_ms),
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "num_poses": int(self.num_poses),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PoseFrame:
        return cls(
            lm_img=np.asarray(d["lm_img"], np.float32),
            lm_world=np.asarray(d["lm_world"], np.float32),
            valid=bool(d["valid"]),
            ts_ns=int(d["ts_ns"]),
            frame_idx=int(d["frame_idx"]),
            inference_ms=float(d.get("inference_ms", 0.0)),
            image_size=tuple(int(v) for v in d["image_size"]),
            num_poses=int(d.get("num_poses", 0)),
        )


@dataclass
class PoseEstimatorConfig:
    """Abschnitt ``pose`` in config.yml."""

    model: str = "full"
    model_dir: str = "models"
    inference_width: int = 640
    num_poses: int = 1
    # Spielflächen-Zuschnitt (normiert, ungespiegeltes Bild): Inferenz nur auf diesem Streifen.
    roi_x: tuple[float, float] = (0.0, 1.0)
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> PoseEstimatorConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known and v is not None})

    @property
    def model_path(self) -> Path:
        if self.model not in MODEL_NAMES:
            raise ValueError(f"pose.model muss einer von {MODEL_NAMES} sein, nicht {self.model!r}")
        return resolve_path(self.model_dir) / f"pose_landmarker_{self.model}.task"


# Gruppen für die Statusmeldung "partial" (welcher Teil fehlt?)
MISSING_GROUPS: dict[str, tuple[int, ...]] = {
    "feet": FEET,
    "hands": (LEFT_WRIST, RIGHT_WRIST),
    "torso": (LEFT_SHOULDER, RIGHT_SHOULDER, 23, 24),
}


def joint_in_frame(lm_img: np.ndarray, min_visibility: float, margin: float = 0.0) -> np.ndarray:
    """``bool[..., 33]``: Landmark sichtbar und innerhalb des Bildes."""
    x, y, vis = lm_img[..., 0], lm_img[..., 1], np.nan_to_num(lm_img[..., VIS], nan=0.0)
    inside = (x >= -margin) & (x <= 1 + margin) & (y >= -margin) & (y <= 1 + margin)
    return inside & (vis >= min_visibility)


def classify_status(pose: PoseFrame, min_visibility: float = 0.5) -> tuple[str, list[str]]:
    """``("ok"|"partial"|"none", fehlende Gruppen)``.

    ``partial``: Eine der ``KEY_JOINTS`` (Schultern, Hüften, Handgelenke, Knöchel) ist
    unsichtbar oder außerhalb des Bildes, z. B. Füße abgeschnitten.
    """
    if not pose.valid:
        return "none", []
    ok = joint_in_frame(pose.lm_img, min_visibility)
    if ok[list(KEY_JOINTS)].all():
        return "ok", []
    missing = [name for name, idx in MISSING_GROUPS.items() if not ok[list(idx)].all()]
    return "partial", missing


class PoseEstimator:
    """Wrapper um ``mediapipe.tasks.python.vision.PoseLandmarker`` im VIDEO-Modus."""

    def __init__(self, cfg: PoseEstimatorConfig, selector: PersonSelector | None = None) -> None:
        self.cfg = cfg
        self.selector = selector or PersonSelector()
        path = cfg.model_path
        if not path.exists():
            raise FileNotFoundError(f"{path} fehlt – scripts/download_models.py ausführen")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=int(cfg.num_poses),
            min_pose_detection_confidence=float(cfg.min_pose_detection_confidence),
            min_pose_presence_confidence=float(cfg.min_pose_presence_confidence),
            min_tracking_confidence=float(cfg.min_tracking_confidence),
            output_segmentation_masks=False,
        )
        t0 = time.perf_counter()
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        log.info(
            "PoseLandmarker '%s' geladen (%.0f ms)", cfg.model, 1000 * (time.perf_counter() - t0)
        )
        self._last_ts_ms = -1

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> PoseEstimator:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _timestamp_ms(self, ts_ns: int) -> int:
        """VIDEO-Modus verlangt streng monoton steigende Zeitstempel (notfalls +1 ms)."""
        ts_ms = int(ts_ns // 1_000_000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        return ts_ms

    def _prepare(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        iw = int(self.cfg.inference_width or w)
        if 0 < iw < w:
            small = cv2.resize(frame_bgr, (iw, round(h * iw / w)), interpolation=cv2.INTER_AREA)
        else:
            small = frame_bgr
        # cvtColor liefert ein neues, C-kontiguierliches Array (mp.Image liest den Rohzeiger).
        return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    def _roi(self, width: int) -> tuple[int, int]:
        lo, hi = (float(v) for v in self.cfg.roi_x)
        x0 = round(min(max(lo, 0.0), 1.0) * width)
        x1 = round(min(max(hi, 0.0), 1.0) * width)
        return (x0, x1) if x1 - x0 >= 32 else (0, width)

    def detect(self, frame_bgr: np.ndarray, ts_ns: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Alle Posen: ``lm_img [N, 33, 5]``, ``lm_world [N, 33, 3]``, Inferenzzeit in ms.

        Mit ``roi_x`` wird nur ein Streifen ausgewertet; x (und z, das MediaPipe in
        Bildbreiten skaliert) werden auf das volle Bild zurückgerechnet.
        """
        w = frame_bgr.shape[1]
        x0, x1 = self._roi(w)
        crop = frame_bgr if (x0, x1) == (0, w) else frame_bgr[:, x0:x1]
        rgb = self._prepare(crop)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t0 = time.perf_counter()
        result = self._landmarker.detect_for_video(image, self._timestamp_ms(ts_ns))
        inference_ms = 1000 * (time.perf_counter() - t0)
        n = len(result.pose_landmarks)
        lm_img = np.full((n, NUM_LANDMARKS, 5), np.nan, np.float32)
        lm_world = np.full((n, NUM_LANDMARKS, 3), np.nan, np.float32)
        for p, landmarks in enumerate(result.pose_landmarks):
            lm_img[p] = [
                (
                    lm.x,
                    lm.y,
                    lm.z,
                    np.nan if lm.visibility is None else lm.visibility,
                    np.nan if lm.presence is None else lm.presence,
                )
                for lm in landmarks
            ]
        for p, landmarks in enumerate(result.pose_world_landmarks):
            lm_world[p] = [(lm.x, lm.y, lm.z) for lm in landmarks]
        if (x0, x1) != (0, w):
            frac = (x1 - x0) / w
            lm_img[..., 0] = x0 / w + lm_img[..., 0] * frac
            lm_img[..., 2] *= frac
        return lm_img, lm_world, inference_ms

    def process(self, frame_bgr: np.ndarray, ts_ns: int, frame_idx: int) -> PoseFrame:
        """Pose der spielenden Person (Personenauswahl bei mehreren Posen)."""
        h, w = frame_bgr.shape[:2]
        lm_img, lm_world, inference_ms = self.detect(frame_bgr, ts_ns)
        idx = self.selector.select(lm_img, aspect=w / h)
        if idx is None:
            return PoseFrame.invalid(ts_ns, frame_idx, (w, h), inference_ms, len(lm_img))
        return PoseFrame(
            lm_img=lm_img[idx],
            lm_world=lm_world[idx],
            valid=True,
            ts_ns=int(ts_ns),
            frame_idx=int(frame_idx),
            inference_ms=inference_ms,
            image_size=(w, h),
            num_poses=len(lm_img),
        )
