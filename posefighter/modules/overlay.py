"""SignalHub-Modul ``overlay``: zeichnet Kamerabild, Skelett, HUD, Laufsteuerung und Cues.

Alle Zeichnungen laufen über GALY (Canvas „Main“, Layer einzeln im Menü „Layer“ schaltbar).
Das Kamerabild wird gespiegelt angezeigt (Signal ``display``, per ``cv2.flip``). Eine
gespiegelte numpy-View ``frame[:, ::-1]`` spart zwar die Kopie im History-Puffer, der
GALY-Blit kopiert sie aber pixelweise (gemessen 8,7 ms statt < 1 ms), siehe
docs/entscheidungen.md.
"""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np
from SignalHub import Module

from posefighter.config import cfg_get
from posefighter.core.timing import FpsMeter, RollingStats, StageTimer
from posefighter.modules.galy_ext import GALYX

log = logging.getLogger(__name__)

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (80, 220, 80)
YELLOW = (0, 220, 255)
RED = (60, 60, 240)
ORANGE = (0, 150, 255)
GREY = (170, 170, 170)


def text_size(text: str, scale: float, thickness: int) -> tuple[int, int]:
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thickness)
    return w, h


def draw_text(
    g: GALYX,
    text: str,
    org: tuple[float, float],
    scale: float,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 2,
    outline: bool = True,
) -> None:
    """Text mit dunkler Kontur, damit er über jedem Kamerabild lesbar bleibt."""
    if outline:
        g.putText(text, org, FONT, scale, BLACK, thickness + 4, lineType=cv2.LINE_AA)
    g.putText(text, org, FONT, scale, color, thickness, lineType=cv2.LINE_AA)


def draw_text_centered(
    g: GALYX,
    text: str,
    center_x: float,
    baseline_y: float,
    scale: float,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 2,
) -> None:
    w, _ = text_size(text, scale, thickness)
    draw_text(g, text, (center_x - w / 2, baseline_y), scale, color, thickness)


def fmt(value: float, spec: str = ".0f", unit: str = "") -> str:
    return "–" if value is None or not np.isfinite(value) else f"{value:{spec}}{unit}"


class Overlay(Module):
    """Visualisierung aller Signale. Rechnet nichts, was andere Module brauchen."""

    def __init__(self) -> None:
        super().__init__(
            inputSignals=[
                "config",
                "frame",
                "frame_ts_ns",
                "frame_idx",
                "frame_size",
                "camera_ok",
                "camera_info",
                "camera_perf",
            ],
            outputSchema={"type": "object", "properties": {"display": {}}},
            name="Overlay",
        )
        self.fps = FpsMeter(60)
        self.latency = RollingStats(120)
        self.loop = RollingStats(120)
        self.stages = StageTimer(120)
        self._last_step_ns = 0
        self._last_frame_idx = None
        self._title_set = False

    # ------------------------------------------------------------------ SignalHub

    def start(self, data: dict) -> dict:
        return {}

    def step(self, data: dict) -> dict:
        cfg = data["config"]
        now = time.perf_counter_ns()
        if self._last_step_ns:
            self.loop.add((now - self._last_step_ns) / 1e6)
        self._last_step_ns = now
        self._set_window_title(cfg)

        frame = data.get("frame")
        size = self._canvas_size(data)
        g = GALYX()
        g.canvas("Main", size, (0, 0, 0), np.uint8)
        out: dict = {}

        g.layer("camera")
        if frame is not None and tuple(frame.shape[1::-1]) == size:
            mirror = bool(cfg_get(cfg, "camera.mirror", True))
            out["display"] = cv2.flip(frame, 1) if mirror else frame
            g.blit("display", (0, 0))

        self._update_timing(data, now)
        g.layer("hud")
        self._draw_hud(g, data, size)

        out["galy"] = g
        return out

    def stop(self, data: dict) -> dict:
        return {}

    # ------------------------------------------------------------------ Hilfen

    def _set_window_title(self, cfg: dict) -> None:
        if self._title_set:
            return
        self._title_set = True
        try:
            import SignalHub.galyQT as gq

            if gq.window is not None:
                name = cfg_get(cfg, "applicationame", "PoseFighter")
                gq.window.setWindowTitle(
                    f"{name} – {cfg_get(cfg, 'app', 'live')} / {cfg_get(cfg, 'mode', 'none')}"
                )
        except Exception:  # nur Kosmetik, darf nie die Pipeline stoppen
            log.debug("Fenstertitel konnte nicht gesetzt werden", exc_info=True)

    @staticmethod
    def _canvas_size(data: dict) -> tuple[int, int]:
        size = data.get("frame_size")
        if size:
            return int(size[0]), int(size[1])
        return 1280, 720

    def _update_timing(self, data: dict, now_ns: int) -> None:
        idx = data.get("frame_idx")
        ts = data.get("frame_ts_ns") or 0
        if idx is None or idx == self._last_frame_idx or ts <= 0:
            return
        self._last_frame_idx = idx
        self.fps.tick(ts)
        self.latency.add((now_ns - ts) / 1e6)
        perf = data.get("camera_perf") or {}
        if "wait_ms" in perf:
            self.stages.add("camera_wait", perf["wait_ms"])

    def _draw_hud(self, g: GALYX, data: dict, size: tuple[int, int]) -> None:
        h = size[1]
        s = h / 720.0
        scale = 0.75 * s
        line_h = int(34 * s)
        info = data.get("camera_info") or {}
        perf = data.get("camera_perf") or {}
        cam_w, cam_h = info.get("actual_size", ["?", "?"])
        interval = fmt(perf.get("capture_interval_ms"), ".1f")
        lines = [
            f"FPS {fmt(self.fps.fps, '.1f')}   Latenz {fmt(self.latency.mean)} ms "
            f"(p95 {fmt(self.latency.p95)} ms)",
            f"Kamera {cam_w}x{cam_h} {info.get('fourcc', '?')}   Intervall {interval} ms   "
            f"verworfen {perf.get('dropped', 0)}",
        ]
        panel_w = int(640 * s)
        g.rectangle((0, 0), (panel_w, int(12 * s + line_h * len(lines))), BLACK, -1, alpha=0.45)
        for i, line in enumerate(lines):
            draw_text(g, line, (int(12 * s), int(line_h * (i + 1) - 6 * s)), scale, WHITE, 2)

        if data.get("camera_ok") is False:
            self._warning(g, "KAMERA GETRENNT", size)

    @staticmethod
    def _warning(g: GALYX, text: str, size: tuple[int, int], row: int = 0) -> None:
        w, h = size
        s = h / 720.0
        scale = 1.6 * s
        tw, th = text_size(text, scale, 4)
        y = int(h * 0.22 + row * (th + 30 * s))
        g.rectangle(
            (w / 2 - tw / 2 - 20 * s, y - th - 16 * s),
            (w / 2 + tw / 2 + 20 * s, y + 16 * s),
            (0, 0, 120),
            -1,
            alpha=0.6,
        )
        draw_text_centered(g, text, w / 2, y, scale, WHITE, 4)
