"""SignalHub-Modul ``cameraModule``: dünne Hülle um :class:`posefighter.core.camera.Camera`."""

from __future__ import annotations

import logging
import time

from SignalHub import Module

from posefighter.config import cfg_get
from posefighter.core.camera import Camera, CameraConfig, ImageCamera

log = logging.getLogger(__name__)


class CameraModule(Module):
    """Liefert pro Engine-Schritt genau ein **neues** Kamerabild (BGR, uint8, ungespiegelt).

    ``step()`` wartet bis ``camera.frame_timeout_ms`` auf ein neues Bild. Kommt keins, werden
    nur ``camera_ok``/``camera_perf`` aktualisiert; ``frame``/``frame_idx`` bleiben aus dem
    Vorschritt im Datenstrom stehen (nachfolgende Module erkennen das am ``frame_idx``).
    """

    def __init__(self) -> None:
        super().__init__(
            inputSignals=["config"],
            outputSchema={
                "type": "object",
                "properties": {
                    "frame": {},
                    "frame_ts_ns": {"type": "integer"},
                    "frame_idx": {"type": "integer"},
                    "frame_size": {},
                    "camera_ok": {"type": "boolean"},
                    "camera_info": {},
                    "camera_perf": {},
                },
            },
            name="Camera Module",
        )
        self.camera: Camera | ImageCamera | None = None

    def start(self, data: dict) -> dict:
        cfg = CameraConfig.from_dict(cfg_get(data["config"], "camera", {}))
        self.camera = ImageCamera(cfg) if cfg.test_image else Camera(cfg)
        info = self.camera.open(raise_on_fail=False)
        size = list(info.actual_size) if info else [cfg.width, cfg.height]
        return {
            "frame": None,
            "frame_ts_ns": 0,
            "frame_idx": -1,
            "frame_size": size,
            "camera_ok": info is not None,
            "camera_info": info.to_dict() if info else None,
            "camera_perf": {},
        }

    def step(self, data: dict) -> dict:
        cam = self.camera
        t0 = time.perf_counter_ns()
        frame = cam.read()
        wait_ms = (time.perf_counter_ns() - t0) / 1e6
        perf = {
            "wait_ms": wait_ms,
            "capture_interval_ms": cam.capture_interval_ms.mean,
            "dropped": cam.dropped,
        }
        if frame is None:
            return {"camera_ok": cam.ok, "camera_perf": perf}
        h, w = frame.image.shape[:2]
        perf["brightness"] = float(frame.image[::16, ::16].mean())  # schwarzes Bild erkennen
        return {
            "frame": frame.image,
            "frame_ts_ns": frame.ts_ns,
            "frame_idx": frame.idx,
            "frame_size": [w, h],
            "camera_ok": True,
            "camera_info": cam.info.to_dict() if cam.info else None,
            "camera_perf": perf,
        }

    def stop(self, data: dict) -> dict:
        if self.camera is not None:
            self.camera.close()
            log.info(
                "Kamera geschlossen: %d Bilder erfasst, %d verarbeitet",
                self.camera.captured,
                self.camera.consumed,
            )
        return {}
