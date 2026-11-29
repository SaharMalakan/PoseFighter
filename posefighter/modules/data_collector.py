"""SignalHub-Modul ``dataCollector``: dünne Hülle um :class:`posefighter.core.collector.Collector`.

Steht in ``--app collect`` vor dem Overlay; das Overlay zeichnet die Cues aus dem Signal
``collector``. Am Ende (Zusammenfassung gezeigt) beendet das Modul die Engine; in ``stop()``
werden ``session.json`` abgeschlossen und ``data/manifest.csv`` aktualisiert.
"""

from __future__ import annotations

import logging
import time

from SignalHub import EngineMode, Module

from posefighter.config import cfg_get
from posefighter.core.collector import Collector, CollectorConfig

log = logging.getLogger(__name__)


class DataCollector(Module):
    """Freihändige Aufnahme nach Protokoll (Cues, Piepton, Qualitätsprüfung, Speichern)."""

    def __init__(self) -> None:
        super().__init__(
            inputSignals=[
                "config",
                "pose",
                "pose_status",
                "calibration",
                "locomotion",
                "camera_info",
                "pose_info",
            ],
            outputSchema={"type": "object", "properties": {"collector": {"type": "object"}}},
            name="Data Collector",
        )
        self.core: Collector | None = None
        self._last_ts: int | None = None

    def start(self, data: dict) -> dict:
        cfg = data["config"]
        context = {
            "camera": data.get("camera_info"),
            "pose_model": cfg_get(cfg, "pose.model"),
            "num_poses": cfg_get(cfg, "pose.num_poses"),
            "mirrored": bool(cfg_get(cfg, "camera.mirror", True)),
            "camera_side": cfg_get(cfg, "camera_side"),
            "config": {
                k: cfg.get(k)
                for k in ("camera", "pose", "preprocessing", "calibration", "locomotion", "collect")
            },
        }
        self.core = Collector(
            CollectorConfig.from_dict(cfg_get(cfg, "collect", {})),
            labels=list(cfg.get("labels") or []),
            display=cfg.get("display"),
            context=context,
        )
        return {"collector": self.core.status()}

    def step(self, data: dict):
        pose = data.get("pose")
        if data.get("camera_info"):
            self.core.context["camera"] = data["camera_info"]
        if not pose or pose.get("ts_ns") == self._last_ts:
            return {"collector": self.core.status()}
        self._last_ts = pose["ts_ns"]
        t0 = time.perf_counter_ns()
        status = self.core.update(
            pose["ts_ns"] / 1e9,
            pose,
            data.get("pose_status"),
            data.get("calibration"),
            data.get("locomotion"),
        )
        status["stage_ms"] = (time.perf_counter_ns() - t0) / 1e6  # Zeit pro Stufe im Debug-HUD
        if self.core.finished:
            return {"collector": status}, EngineMode.TERMINATE
        return {"collector": status}

    def stop(self, data: dict) -> dict:
        if self.core is None:
            return {}
        self.core.finish()
        try:
            from posefighter.dataset_index import build_manifest

            df = build_manifest(self.core.cfg.out_dir)
            log.info("Manifest aktualisiert: %d Clips", len(df))
        except Exception:  # Manifest lässt sich jederzeit neu erzeugen – Aufnahme nie gefährden
            log.exception("Manifest konnte nicht aktualisiert werden")
        log.info(
            "Session %s beendet: %s (Ordner %s)",
            self.core.session_id,
            self.core.counts,
            self.core.session_dir,
        )
        return {}
