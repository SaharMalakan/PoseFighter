"""SignalHub-Modul ``poseDetector``: dünne Hülle um :class:`PoseEstimator` + Personenauswahl.

Dieses Modul wird für Record/Replay aufgezeichnet (``recorder.record: [poseDetector]``).
Deshalb enthält ``pose`` alles, was nachfolgende Module brauchen – auch Bildgröße und
Zeitstempel –, damit das Replay ganz ohne Kamera auskommt.
"""

from __future__ import annotations

import logging
import time

from SignalHub import Module

from posefighter.config import cfg_get
from posefighter.core.person_select import PersonSelector, PersonSelectorConfig
from posefighter.core.pose_estimator import (
    PoseEstimator,
    PoseEstimatorConfig,
    PoseFrame,
    classify_status,
)

log = logging.getLogger(__name__)


class PoseDetector(Module):
    """Pro neuem Kamerabild eine Pose (``pose``) und deren Status (``ok``/``partial``/``none``)."""

    def __init__(self) -> None:
        super().__init__(
            inputSignals=["config", "frame", "frame_ts_ns", "frame_idx", "frame_size", "camera_ok"],
            outputSchema={
                "type": "object",
                "properties": {
                    "pose": {},
                    "pose_status": {"enum": ["ok", "partial", "none"]},
                    "pose_info": {},
                },
            },
            name="Pose Detector",
        )
        self.estimator: PoseEstimator | None = None
        self._last_idx: int | None = None
        self._lost_reported = False
        self._min_vis = 0.5
        self._model = "?"

    def start(self, data: dict) -> dict:
        cfg = data["config"]
        pose_cfg = PoseEstimatorConfig.from_dict(cfg_get(cfg, "pose", {}))
        selector = PersonSelector(PersonSelectorConfig.from_dict(cfg_get(cfg, "person", {})))
        self.estimator = PoseEstimator(pose_cfg, selector)
        self._min_vis = float(cfg_get(cfg, "preprocessing.min_visibility", 0.5))
        self._model = pose_cfg.model
        return {"pose": None, "pose_status": "none", "pose_info": {"model": self._model}}

    def step(self, data: dict) -> dict:
        frame = data.get("frame")
        idx = data.get("frame_idx")
        size = data.get("frame_size") or [1280, 720]
        if frame is None or idx is None or idx == self._last_idx:
            # Kein neues Bild. Ist die Kamera weg, einmal eine ungültige Pose melden,
            # damit die Laufsteuerung sofort stoppt (Sicherheit).
            if data.get("camera_ok") is False and not self._lost_reported:
                self._lost_reported = True
                pose = PoseFrame.invalid(
                    time.perf_counter_ns(), idx if idx is not None else -1, size
                )
                return self._outputs(pose, 0.0)
            return {}
        self._last_idx = idx
        self._lost_reported = False
        t0 = time.perf_counter_ns()
        pose = self.estimator.process(frame, int(data["frame_ts_ns"]), int(idx))
        return self._outputs(pose, (time.perf_counter_ns() - t0) / 1e6)

    def _outputs(self, pose: PoseFrame, stage_ms: float) -> dict:
        status, missing = classify_status(pose, self._min_vis)
        return {
            "pose": pose.to_dict(),
            "pose_status": status,
            "pose_info": {
                "model": self._model,
                "missing": missing,
                "num_poses": pose.num_poses,
                "inference_ms": pose.inference_ms,
                "stage_ms": stage_ms,
            },
        }

    def stop(self, data: dict) -> dict:
        if self.estimator is not None:
            self.estimator.close()
        return {}
