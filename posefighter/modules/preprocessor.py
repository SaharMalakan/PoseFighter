"""SignalHub-Modul ``preprocessor``: Merkmale (Normalisierung, Root-Motion) und Kalibrierung."""

from __future__ import annotations

import time

import numpy as np
from SignalHub import Module

from posefighter.config import cfg_get
from posefighter.core.calibration import CalibrationConfig, Calibrator
from posefighter.core.normalization import (
    FeatureConfig,
    FeatureExtractor,
    TurnConfig,
    camera_facing,
)


class Preprocessor(Module):
    """Pro neuer Pose: ``features`` (normiert, roh/ungefiltert + geglättete Anzeige-Landmarks)
    und ``calibration`` (Zustand, Fortschritt, Ergebnis)."""

    def __init__(self) -> None:
        super().__init__(
            inputSignals=["config", "pose", "pose_status"],
            outputSchema={
                "type": "object",
                "properties": {"features": {}, "calibration": {"type": "object"}},
            },
            name="Preprocessor",
        )
        self.extractor: FeatureExtractor | None = None
        self.calibrator: Calibrator | None = None
        self._last_ts: int | None = None

    def start(self, data: dict) -> dict:
        cfg = data["config"]
        fcfg = FeatureConfig.from_dict(cfg_get(cfg, "preprocessing", {}))
        fcfg.fixed_facing = camera_facing(cfg_get(cfg, "camera_side"))
        self.extractor = FeatureExtractor(
            fcfg, TurnConfig.from_dict(cfg_get(cfg, "projectile", {}))
        )
        self.calibrator = Calibrator(CalibrationConfig.from_dict(cfg_get(cfg, "calibration", {})))
        return {"features": None, "calibration": self.calibrator.status()}

    def step(self, data: dict) -> dict:
        pose = data.get("pose")
        if not pose or pose.get("ts_ns") == self._last_ts:
            return {}  # keine neue Pose → Signale aus dem Vorschritt bleiben stehen
        self._last_ts = pose["ts_ns"]
        t0 = time.perf_counter_ns()
        lm = np.asarray(pose["lm_img"])
        size = pose["image_size"]
        m = self.extractor.measure(lm, bool(pose["valid"]), int(pose["ts_ns"]), size)
        if self.calibrator.update(m, data.get("pose_status") == "ok"):
            self.extractor.set_calibration(self.calibrator.result)
        features = self.extractor.features(lm, m, int(pose["frame_idx"]), size)
        features["stage_ms"] = (time.perf_counter_ns() - t0) / 1e6
        return {"features": features, "calibration": self.calibrator.status()}

    def stop(self, data: dict) -> dict:
        return {}
