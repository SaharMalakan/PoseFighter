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
from posefighter.core.locomotion import screen_direction
from posefighter.core.timing import FpsMeter, RollingStats, StageTimer
from posefighter.modules.galy_ext import GALYX
from posefighter.modules.overlay_widgets import (
    LocoGraph,
    draw_action,
    draw_check,
    draw_collector,
    draw_game,
    draw_head_reference,
    draw_lean_arrows,
    draw_lean_bar,
)

log = logging.getLogger(__name__)

ARROWS = {-1: "←", 0: "●", 1: "→"}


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
                "locomotion",
                "collector",
                "action",
            ],
            outputSchema={"type": "object", "properties": {"display": {}}},
            name="Overlay",
        )
        self.fps = FpsMeter(60)
        self.latency = RollingStats(120)
        self.decision_latency = RollingStats(300)
        self.loop = RollingStats(120)
        self.stages = StageTimer(120)
        self.graph = LocoGraph()
        self._last_step_ns = 0
        self._last_log_ns = 0
        self._last_ts = None
        self._title_set = False
        self._flash_dir = 0
        self._flash_until = 0
        self._replay_anchor: tuple[float, float] | None = None

    # ------------------------------------------------------------------ SignalHub

    def start(self, data: dict) -> dict:
        self.graph = LocoGraph(float(cfg_get(data["config"], "overlay.graph_seconds", 5.0)))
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
        loco = data.get("locomotion") or {}
        lm_disp = None

        g.layer("skeleton")
        if pose is not None and pose.get("valid"):
            min_vis = float(cfg_get(cfg, "preprocessing.min_visibility", 0.5))
            lm_disp = self._display_landmarks(pose, data.get("features"))
            draw_skeleton(g, lm_disp, size, mirror, min_vis)

        g.layer("locomotion")
        if loco and cfg_get(cfg, "locomotion.mode", "head_lean") != "off":
            ahead = screen_direction(1, loco.get("facing", 1), mirror)  # Bildrichtung von „vor“
            if loco.get("event") == "tap" and loco.get("new"):
                self._flash_dir = int(loco.get("move_tap", 0)) * ahead
                self._flash_until = now + 300_000_000  # 0,3 s aufblitzen
            flash = self._flash_dir if now < self._flash_until else 0
            if lm_disp is not None and loco.get("state") != "calibrating":
                draw_head_reference(g, lm_disp, loco, size, mirror)
            if loco.get("state") != "calibrating":
                draw_lean_arrows(g, loco, size, ahead, flash)
                draw_lean_bar(g, loco, size, ahead)

        g.layer("hud")
        self._draw_hud(g, data, size, mirror)
        self._draw_calibration(g, data.get("calibration"), data.get("pose_status"), size)

        g.layer("debug")
        self._draw_debug(g, data.get("features"), size, mirror)
        self._draw_stages(g, size)

        collector = data.get("collector")
        if collector:
            g.layer("collector")
            draw_collector(g, collector, size)

        if loco.get("check"):
            g.layer("collector")
            draw_check(g, loco["check"], size)

        action = data.get("action")
        if action and not collector:
            g.layer("action")
            draw_action(g, action, size, cfg_get(cfg, "display.labels", {}) or {})
        if loco.get("game"):
            g.layer("action")
            draw_game(g, loco["game"], size)

        # Verlaufsgraph kostet Zeichenzeit: bei der Aufnahme und im Spiel (--app play) aus
        if loco and not collector and cfg_get(cfg, "app", "live") != "play":
            self.graph.add(loco)
            self.graph.draw(g, loco)
        self.stages.add("overlay", (time.perf_counter_ns() - now) / 1e6)
        if now - self._last_log_ns > 10e9:  # alle 10 s ins Log: FPS und Zeit pro Stufe
            self._last_log_ns = now
            stages = ", ".join(f"{k} {self.stages.stats(k).mean:.1f}" for k in self.stages.names())
            log.info("FPS %.1f, Schleife %.1f ms, Stufen ms: %s", self.fps.fps, self.loop.mean,
                     stages)  # fmt: skip

        out["galy"] = g
        self._pace_replay(cfg, pose)
        return out

    def _pace_replay(self, cfg: dict, pose: dict | None) -> None:
        """Im Replay mit Originaltempo abspielen (sonst so schnell wie der Timer erlaubt)."""
        if cfg_get(cfg, "mode") != "replay" or not cfg_get(cfg, "overlay.replay_realtime", True):
            return
        if not pose or not pose.get("ts_ns"):
            return
        t_rec, t_wall = pose["ts_ns"] / 1e9, time.perf_counter()
        if self._replay_anchor is None:
            self._replay_anchor = (t_rec, t_wall)
            return
        delay = (self._replay_anchor[1] + t_rec - self._replay_anchor[0]) - t_wall
        if delay > 0:
            time.sleep(min(delay, 0.25))
        elif delay < -0.5:  # pausiert oder zu langsam → neu synchronisieren
            self._replay_anchor = (t_rec, t_wall)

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
        feats = data.get("features") or {}
        if "stage_ms" in feats:
            self.stages.add("preprocess", feats["stage_ms"])
        act = data.get("action") or {}
        if "stage_ms" in act and act.get("ts_ns") == ts:
            self.stages.add("action", act["stage_ms"])
        col = data.get("collector") or {}
        if "stage_ms" in col:
            self.stages.add("collector", col["stage_ms"])
        loco = data.get("locomotion") or {}
        if loco.get("new") and loco.get("ts_ns") == ts:
            self.stages.add("locomotion", loco.get("stage_ms", np.nan))
            if cfg_get(data["config"], "mode") != "replay":
                self.decision_latency.add(loco.get("latency_ms", np.nan))

    def _draw_hud(self, g: GALYX, data: dict, size: tuple[int, int], mirror: bool) -> None:
        h = size[1]
        s = h / 720.0
        scale = 0.68 * s
        line_h = int(31 * s)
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
                f"Kamera {info.get('variant') or info.get('fourcc', '?')} ({cam_w}x{cam_h})   "
                f"Intervall {interval} ms   verworfen {perf.get('dropped', 0)}"
            )
        if pose_info:
            inf = self.stages.stats("inference")
            lines.append(
                f"Pose {pose_info.get('model', '?')}   Inferenz {fmt(inf.mean)} ms "
                f"(p95 {fmt(inf.p95)})   Status {status}   Personen {pose_info.get('num_poses', 0)}"
            )
        loco = data.get("locomotion") or {}
        if loco.get("state"):
            lat = self.decision_latency
            mode = "early" if loco.get("early_press") else "Klick/Halten"
            move = screen_direction(loco.get("move_hold", 0), loco.get("facing", 1), mirror)
            lines.append(
                f"Laufen ({mode}): {loco['state'].upper()} {ARROWS[move]}"
                f"   d {fmt(loco.get('offset'), '+.2f')}   Capture→Entscheidung "
                f"{fmt(lat.mean)} ms (p95 {fmt(lat.p95)})"
            )
        panel_w = max(text_size(line, scale, 2)[0] for line in lines) + int(24 * s)
        g.rectangle((0, 0), (panel_w, int(12 * s + line_h * len(lines))), BLACK, -1, alpha=0.5)
        for i, line in enumerate(lines):
            draw_text(g, line, (int(12 * s), int(line_h * (i + 1) - 6 * s)), scale, WHITE, 2, False)

        game = (data.get("locomotion") or {}).get("game") or {}
        # im Spiel hat das HUD 4 Zeilen: Warnungen etwas tiefer, damit sie es nicht verdecken
        row = 0.6 if game else 0
        if data.get("camera_ok") is False:
            self._warning(g, "KAMERA GETRENNT", size, row)
            row += 1
        dark = perf.get("brightness") is not None and perf["brightness"] < 10
        if game and not game.get("focused") and not game.get("paused"):
            self._warning(g, "SPIEL NICHT IM VORDERGRUND", size, row)
            self._warning(g, "Spiel anklicken", size, row + 1)
            row += 2
        if info and (info.get("test_ok") is False or dark):
            # kurze Zeilen: bei 640 px Breite passt der große Warntext sonst nicht
            self._warning(g, "KAMERA BELEGT?", size, row)
            self._warning(g, "Teams, Camo, 2. Fenster", size, row + 1)
            self._warning(g, "schließen", size, row + 2)
            row += 3
        if pose_info:
            missing = pose_info.get("missing") or []
            if status == "none":
                self._warning(g, "KEINE PERSON", size, row)
            elif status == "partial":
                text = "FÜSSE NICHT IM BILD" if "feet" in missing else "KÖRPER NICHT GANZ IM BILD"
                self._warning(g, text, size, row)
            feats_hud = data.get("features") or {}
            # Projektil nur bei ganz sichtbarer, kalibrierter Person (sonst sieht z. B. jemand,
            # der frontal vor dem Laptop sitzt, „gedreht“ aus); grüner Hinweis rechts, keine
            # rote Warnung in der Mitte (dort liegen Warnungen und Anleitung)
            if feats_hud.get("turned") and status == "ok" and feats_hud.get("calibrated"):
                charge = game.get("charge")  # nur im Spiel: Aufladen der Super 0…1
                ready = "SUPER READY" if charge == 1.0 else "PROJEKTIL BEREIT"
                text = "PROJEKTIL!" if feats_hud.get("push") else ready
                tw, th = text_size(text, 1.1 * s, 3)
                x0, y0 = size[0] - tw - 40 * s, 200 * s
                g.rectangle((x0 - 14 * s, y0 - th - 14 * s), (x0 + tw + 14 * s, y0 + 14 * s),
                            (0, 90, 0), -1, alpha=0.7)  # fmt: skip
                if charge is not None:
                    g.rectangle((x0, y0 + 18 * s), (x0 + tw, y0 + 28 * s), (70, 70, 70), -1)
                    g.rectangle((x0, y0 + 18 * s), (x0 + tw * charge, y0 + 28 * s), YELLOW, -1)
                draw_text(g, text, (x0, y0), 1.1 * s, WHITE, 3, False)
            if feats_hud.get("facing_mismatch"):
                self._warning(g, "Kameraseite falsch eingestellt? (--camera_side)", size, row + 1)
            if pose_info.get("num_poses", 0) > 1:
                draw_text(
                    g,
                    "Mehrere Personen erkannt – Spieler wird verfolgt",
                    (int(12 * s), int(h - 20 * s)),
                    0.8 * s,
                    YELLOW,
                    2,
                )

    def _draw_stages(self, g: GALYX, size: tuple[int, int]) -> None:
        """Mittlere Zeit pro Stufe in ms (Layer „debug“): Wo geht die Bildrate verloren?"""
        w, h = size
        s = h / 720.0
        names = {"camera_wait": "Kamera", "inference": "Pose", "preprocess": "Prep",
                 "locomotion": "Lauf", "action": "Netz", "collector": "Aufn.",
                 "overlay": "Zeichnen"}  # fmt: skip
        parts = [
            f"{label} {fmt(self.stages.stats(key).mean)}"
            for key, label in names.items()
            if key in self.stages.names()
        ]
        if not parts:
            return
        text = "ms: " + " | ".join(parts) + f" | Schleife {fmt(self.loop.mean)}"
        g.rectangle((0, h - 34 * s), (w, h), BLACK, -1, alpha=0.5)
        draw_text(g, text, (10 * s, h - 10 * s), 0.6 * s, WHITE, 1, False)

    @staticmethod
    def _draw_debug(g: GALYX, feats: dict | None, size: tuple[int, int], mirror: bool) -> None:
        """Merkmale des Preprocessors (oben rechts, Layer „debug“ im Menü abschaltbar)."""
        if not feats or not feats.get("valid"):
            return
        w, h = size
        s = h / 720.0
        vel = feats["root_vel"]
        look = ARROWS[screen_direction(1, feats["facing"], mirror)]
        lines = [
            f"L0 {feats['scale']:.3f} ({feats['torso_len_px']:.0f} px)"
            + ("" if feats["calibrated"] else " vorl."),
            f"Höhe {feats['root_height']:+.2f}   v_y {vel[1]:+.1f}",
            f"Kopf vor {feats['head_offset']:+.2f}   Blick {look} "
            f"({fmt(feats['facing_score'], '+.2f')})",
            f"Knöchel {fmt(feats['ankle_lift'], '.2f')}   "
            f"Rumpf {'aufrecht' if feats['upright'] else 'geneigt'}",
        ]
        x0, line_h = w - 330 * s, 28 * s
        g.rectangle((x0, 0), (w, 12 * s + line_h * len(lines)), BLACK, -1, alpha=0.45)
        for i, line in enumerate(lines):
            draw_text(g, line, (x0 + 10 * s, line_h * (i + 1) - 4 * s), 0.6 * s, WHITE, 1, False)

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
    def _warning(g: GALYX, text: str, size: tuple[int, int], row: float = 0) -> None:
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
