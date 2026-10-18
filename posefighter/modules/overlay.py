"""SignalHub-Modul ``overlay``: zeichnet Kamerabild, Skelett, HUD, Laufsteuerung und Cues.

Alle Zeichnungen laufen über GALY (Canvas „Main“, Layer einzeln im Menü „Layer“ schaltbar).
Das Kamerabild wird gespiegelt angezeigt (Signal ``display``, per ``cv2.flip``). Eine
gespiegelte numpy-View ``frame[:, ::-1]`` spart zwar die Kopie im History-Puffer, der
GALY-Blit kopiert sie aber pixelweise (gemessen 8,7 ms statt < 1 ms), siehe
docs/entscheidungen.md. Landmarks werden beim Zeichnen gespiegelt (``x → 1 − x``).
"""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np
from SignalHub import Module

from posefighter.config import cfg_get
from posefighter.core.drawing import (
    BLACK,
    WHITE,
    YELLOW,
    draw_skeleton,
    draw_text,
    draw_text_centered,
    text_size,
)
from posefighter.core.timing import FpsMeter, RollingStats, StageTimer
from posefighter.modules.galy_ext import GALYX

log = logging.getLogger(__name__)


def fmt(value: float | None, spec: str = ".0f", unit: str = "") -> str:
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
                "pose",
                "pose_status",
                "pose_info",
                "features",
                "calibration",
            ],
            outputSchema={"type": "object", "properties": {"display": {}}},
            name="Overlay",
        )
        self.fps = FpsMeter(60)
        self.latency = RollingStats(120)
        self.loop = RollingStats(120)
        self.stages = StageTimer(120)
        self._last_step_ns = 0
        self._last_ts = None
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

        mirror = bool(cfg_get(cfg, "camera.mirror", True))
        frame = data.get("frame")
        pose = data.get("pose")
        size = self._canvas_size(data)
        g = GALYX()
        g.canvas("Main", size, (0, 0, 0), np.uint8)
        out: dict = {}

        g.layer("camera")
        if frame is not None and tuple(frame.shape[1::-1]) == size:
            out["display"] = cv2.flip(frame, 1) if mirror else frame
            g.blit("display", (0, 0))

        self._update_timing(data, now)

        g.layer("skeleton")
        if pose is not None and pose.get("valid"):
            min_vis = float(cfg_get(cfg, "preprocessing.min_visibility", 0.5))
            draw_skeleton(
                g, self._display_landmarks(pose, data.get("features")), size, mirror, min_vis
            )

        g.layer("hud")
        self._draw_hud(g, data, size)
        self._draw_calibration(g, data.get("calibration"), data.get("pose_status"), size)

        out["galy"] = g
        return out

    @staticmethod
    def _display_landmarks(pose: dict, features: dict | None) -> np.ndarray:
        """Geglättete Landmarks (One-Euro, nur Anzeige) mit den Visibility-Werten der Rohpose."""
        lm = pose["lm_img"]
        smooth = (features or {}).get("lm_smooth")
        if smooth is None or features.get("ts_ns") != pose.get("ts_ns"):
            return lm
        out = np.array(lm, copy=True)
        out[:, :2] = smooth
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
        if not size and data.get("pose"):
            size = data["pose"].get("image_size")  # Replay ohne Kamera
        if size:
            return int(size[0]), int(size[1])
        return 1280, 720

    def _update_timing(self, data: dict, now_ns: int) -> None:
        """Statistiken nur einmal pro neuem Bild (gleiche Zeitstempel = kein neues Bild)."""
        pose = data.get("pose")
        ts = (pose or {}).get("ts_ns") or data.get("frame_ts_ns") or 0
        if ts <= 0 or ts == self._last_ts:
            return
        self._last_ts = ts
        self.fps.tick(ts)
        if cfg_get(data["config"], "mode") != "replay":
            self.latency.add((now_ns - ts) / 1e6)
        perf = data.get("camera_perf") or {}
        if "wait_ms" in perf:
            self.stages.add("camera_wait", perf["wait_ms"])
        info = data.get("pose_info") or {}
        if "inference_ms" in info:
            self.stages.add("inference", info["inference_ms"])
            self.stages.add("pose", info["stage_ms"])

    def _draw_hud(self, g: GALYX, data: dict, size: tuple[int, int]) -> None:
        h = size[1]
        s = h / 720.0
        scale = 0.75 * s
        line_h = int(34 * s)
        info = data.get("camera_info") or {}
        perf = data.get("camera_perf") or {}
        pose_info = data.get("pose_info") or {}
        status = data.get("pose_status") or "none"
        lines = [
            f"FPS {fmt(self.fps.fps, '.1f')}   Latenz {fmt(self.latency.mean)} ms "
            f"(p95 {fmt(self.latency.p95)} ms)",
        ]
        if info:
            cam_w, cam_h = info.get("actual_size", ["?", "?"])
            interval = fmt(perf.get("capture_interval_ms"), ".1f")
            lines.append(
                f"Kamera {cam_w}x{cam_h} {info.get('fourcc', '?')}   Intervall {interval} ms   "
                f"verworfen {perf.get('dropped', 0)}"
            )
        if pose_info:
            inf = self.stages.stats("inference")
            lines.append(
                f"Pose {pose_info.get('model', '?')}   Inferenz {fmt(inf.mean)} ms "
                f"(p95 {fmt(inf.p95)})   Status {status}   Personen {pose_info.get('num_poses', 0)}"
            )
        feats = data.get("features") or {}
        if feats.get("valid"):
            vel = feats["root_vel"]
            lines.append(
                f"L0 {feats['scale']:.3f} ({feats['torso_len_px']:.0f} px)  Höhe "
                f"{feats['root_height']:+.2f}  v_y {vel[1]:+.1f}  Kopf H "
                f"{feats['head_offset_hip']:+.2f} S {feats['head_offset_shoulder']:+.2f}  "
                f"Knöchel {fmt(feats['ankle_lift'], '.2f')}"
                + ("" if feats["calibrated"] else "  (vorl.)")
            )
        panel_w = int(700 * s)
        g.rectangle((0, 0), (panel_w, int(12 * s + line_h * len(lines))), BLACK, -1, alpha=0.45)
        for i, line in enumerate(lines):
            draw_text(g, line, (int(12 * s), int(line_h * (i + 1) - 6 * s)), scale, WHITE, 2)

        row = 0
        if data.get("camera_ok") is False:
            self._warning(g, "KAMERA GETRENNT", size, row)
            row += 1
        if pose_info:
            missing = pose_info.get("missing") or []
            if status == "none":
                self._warning(g, "KEINE PERSON", size, row)
            elif status == "partial":
                text = "FÜSSE NICHT IM BILD" if "feet" in missing else "KÖRPER NICHT GANZ IM BILD"
                self._warning(g, text, size, row)
            if pose_info.get("num_poses", 0) > 1:
                draw_text(
                    g,
                    "Mehrere Personen erkannt – Spieler wird verfolgt",
                    (int(12 * s), int(h - 20 * s)),
                    0.8 * s,
                    YELLOW,
                    2,
                )

    @staticmethod
    def _draw_calibration(
        g: GALYX, cal: dict | None, pose_status: str | None, size: tuple[int, int]
    ) -> None:
        """Kalibrier-Hinweis mit Fortschrittsbalken, solange nicht kalibriert."""
        if not cal or cal.get("state") == "done" or pose_status == "none":
            return
        w, h = size
        s = h / 720.0
        x0, x1 = w * 0.2, w * 0.8
        y0, y1 = h - 150 * s, h - 40 * s
        g.rectangle((x0, y0), (x1, y1), BLACK, -1, alpha=0.55)
        draw_text_centered(g, "KALIBRIERUNG", w / 2, y0 + 34 * s, 0.9 * s, YELLOW, 2)
        draw_text_centered(g, cal.get("message", ""), w / 2, y0 + 70 * s, 0.8 * s, WHITE, 2)
        bx0, bx1, by0, by1 = x0 + 20 * s, x1 - 20 * s, y1 - 26 * s, y1 - 12 * s
        g.rectangle((bx0, by0), (bx1, by1), (90, 90, 90), -1)
        prog = float(cal.get("progress", 0.0))
        if prog > 0:
            g.rectangle((bx0, by0), (bx0 + (bx1 - bx0) * prog, by1), (80, 220, 80), -1)

    @staticmethod
    def _warning(g: GALYX, text: str, size: tuple[int, int], row: int = 0) -> None:
        w, h = size
        s = h / 720.0
        scale = 1.6 * s
        tw, th = text_size(text, scale, 4)
        y = int(h * 0.22 + row * (th + 40 * s))
        g.rectangle(
            (w / 2 - tw / 2 - 20 * s, y - th - 16 * s),
            (w / 2 + tw / 2 + 20 * s, y + 16 * s),
            (0, 0, 120),
            -1,
            alpha=0.6,
        )
        draw_text_centered(g, text, w / 2, y, scale, WHITE, 4)
