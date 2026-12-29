"""SignalHub-Modul ``locomotionModule``: dünne Hülle um :class:`HeadLeanController`, (live/play,
falls trainiert) das Aktionsnetz :class:`~posefighter.core.action.ActionClassifier` und (nur
``--app play``) die Spielsteuerung :class:`~posefighter.core.action.GameController`."""

from __future__ import annotations

import atexit
import ctypes
import logging
import time

from SignalHub import Module

from posefighter.config import cfg_get
from posefighter.core.collector import Beeper, hand_raised
from posefighter.core.locomotion import (
    CALIBRATING,
    HeadLeanController,
    LeanCheck,
    LeanConfirm,
    LocomotionConfig,
)
from posefighter.paths import resolve_path

log = logging.getLogger(__name__)


class LocomotionModule(Module):
    """Gibt ``locomotion`` aus: ``move_hold``/``move_tap`` (+1 vor, −1 zurück), Blickrichtung
    ``facing`` (für die Bildschirmrichtung), Zustand, Offset, Latenz."""

    def __init__(self) -> None:
        super().__init__(
            inputSignals=["config", "pose", "features", "pose_status", "calibration"],
            outputSchema={
                "type": "object",
                "properties": {"locomotion": {"type": "object"}, "action": {}},
            },
            name="Locomotion Module",
        )
        self.ctrl: HeadLeanController | None = None
        self._last_ts: int | None = None
        self._cal_count = -1
        self._prev: dict = {}
        self.check: LeanCheck | None = None  # geführter Check in der Live-Ansicht
        self._check_done_t: float | None = None
        self.beeper = Beeper(False)
        self.classifier = None  # Aktionsnetz (live/play, wenn models/action existiert)
        self.confirm: LeanConfirm | None = None  # Lehnen vom Netz bestätigt (net_confirm)
        self.game = None  # Spielsteuerung (nur --app play)
        self._gesture_margin = 0.4  # wie bei der Aufnahme (collect.gesture_margin)
        self.hotkeys = None
        self._window_title = ""
        self._fg_title: str | None = None
        self.side_auto = None  # automatischer Seitenwechsel
        self._side_mode = "off"
        self._side_applied = 0

    def start(self, data: dict) -> dict:
        self.ctrl = HeadLeanController(
            LocomotionConfig.from_dict(cfg_get(data["config"], "locomotion", {}))
        )
        self._prev = {
            "move_hold": 0,
            "move_tap": 0,
            "state": CALIBRATING,
            "facing": 1,
            "new": False,
        }
        cfg = data["config"]
        app = cfg_get(cfg, "app", "live")
        if app == "live":
            self.check = LeanCheck.load(cfg_get(cfg, "check.protocol", "protocols/check.yml"))
            self.beeper = Beeper(bool(cfg_get(cfg, "collect.beep", True)))
            self._prev["check"] = self.check.status()
        if app in ("live", "play"):
            self._load_classifier(cfg)
        net = cfg_get(cfg, "locomotion.net_confirm", {})
        if self.classifier is not None and net.get("enabled"):
            # nur live: train.py bestimmt aus enter_threshold weiter die Labels für lean
            self.confirm = LeanConfirm(net["prob"])
            self.ctrl.cfg.enter_threshold = float(net["enter"])
            self.ctrl.cfg.exit_threshold = float(net["exit"])
        if app == "play":
            self._start_game(cfg)
        return {"locomotion": self._prev, "action": None}

    def _start_game(self, cfg: dict) -> None:
        """``--app play``: Tasten per SendInput, F8/F9 global, Fokus-Prüfung (Teil C)."""
        from posefighter.core.action import GameController, Hotkeys, KeyboardSender, KeyOutput

        keys = cfg_get(cfg, "keys", {}) or {}
        output = KeyOutput(KeyboardSender(), float(keys.get("watchdog_s", 0.4)))
        self.game = GameController(
            keys, cfg_get(cfg, "actions", {}), output, cfg_get(cfg, "projectile", {})
        )
        self._window_title = str(keys.get("window_title", "")).lower()
        self._gesture_margin = float(cfg_get(cfg, "collect.gesture_margin", 0.4))
        output.start()
        self.hotkeys = Hotkeys()
        # Spiel und Pose teilen sich die CPU: PoseFighter „höher als normal“ (nicht „hoch“,
        # sonst ruckelt das Spiel)
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass(ctypes.c_void_p(kernel32.GetCurrentProcess()), 0x8000)
        atexit.register(self._close_game)  # auch bei Absturz: alle Tasten los
        log.info("Spielsteuerung %s: Tasten %s, Seite %s, Fenster '%s' (F8 Seite, F9 Pause)",
                 self.game.label, self.game.keys, self.game.side, self._window_title)  # fmt: skip
        self._start_side_auto(cfg)

    def _start_side_auto(self, cfg: dict) -> None:
        """Seitenwechsel aus dem Spielbild (eigener Thread); ohne dxcam/Fenster: nur F8."""
        from posefighter.core.screen_side import ScreenSide, SideConfig

        side_cfg = SideConfig.from_dict(cfg_get(cfg, "side_auto", {}))
        self._side_mode = side_cfg.mode
        if side_cfg.mode == "off":
            return
        try:
            self.side_auto = ScreenSide(side_cfg)
            self.side_auto.start()
            log.info("Seitenwechsel automatisch: %s (Fenster '%s')", side_cfg.mode,
                     side_cfg.window_title)  # fmt: skip
        except Exception:
            log.exception("Seitenwechsel automatisch nicht verfügbar – nur F8")
            self.side_auto = None

    def _close_game(self) -> None:
        if self.side_auto is not None:
            self.side_auto.stop()
        if self.game is not None:
            self.game.output.close()
        if self.hotkeys is not None:
            self.hotkeys.stop()

    def _game_step(
        self,
        t_s: float,
        feats: dict,
        act: dict | None,
        loc: dict,
        ok: bool,
        pose: dict | None = None,
    ) -> dict:
        from posefighter.core.action import foreground_title

        for key in self.hotkeys.poll():
            if key == "f8":
                self.game.toggle_side()
                log.info("F8: Spielerseite %s", self.game.side)
                if self.side_auto is not None:
                    self.side_auto.manual(self.game.side)
            elif key == "f9":
                self.game.toggle_pause()
                log.info("F9: %s", "Pause" if self.game.paused else "weiter")
        visible = pose is not None and bool(pose.get("valid"))
        hands = hand_raised(pose["lm_img"], self._gesture_margin) if visible else 0
        if self.game.update_gesture(t_s, hands):
            log.info("Pause-Geste: %s", "Pause" if self.game.paused else "weiter")
        title = foreground_title()
        if title != self._fg_title:
            self._fg_title = title
            log.info("Vordergrund: '%s'", title)
        focused = bool(self._window_title) and self._window_title in title.lower()
        try:
            status = self.game.update(
                t_s, act, int(loc.get("move_hold", 0)), ok, focused, int(feats["ts_ns"]),
                turned=bool(feats.get("turned")),
            )  # fmt: skip
        except Exception:
            self.game.release()
            raise
        status["foreground"] = title
        if self.side_auto is not None:
            status["side_auto"] = self._side_step()
            status["side"] = self.game.side
        return status

    def _side_step(self) -> str:
        """Gehaltene Richtung an den Seiten-Thread, neue Auto-Umschaltung übernehmen (nur on)."""
        from posefighter.core.screen_side import status_text

        self.side_auto.set_input(self.game.held_screen_dir(), self.game.busy)
        st = self.side_auto.poll()
        n = int(st.get("switches", 0))
        if n != self._side_applied:
            self._side_applied = n
            if self._side_mode == "on" and st.get("side") != self.game.side:
                self.game.set_side(st["side"])
                log.info("Seite automatisch → %s (%s)", st["side"], st.get("reason"))
            elif self._side_mode == "shadow":
                log.info("AUTO würde: %s, Grund: %s (Seite %s)", str(st.get("side")).upper(),
                         st.get("reason"), self.game.side)  # fmt: skip
        return status_text(st, self._side_mode)

    def _load_classifier(self, cfg: dict) -> None:
        model_dir = resolve_path(cfg_get(cfg, "action.model", "models/action"))
        if not bool(cfg_get(cfg, "action.show", True)) or not (model_dir / "model.json").exists():
            return
        import torch

        from posefighter.core.action import ActionClassifier

        torch.set_num_threads(1)  # neben MediaPipe: ein Kern reicht für ~45 k Parameter
        self.classifier = ActionClassifier(model_dir)
        log.info("Aktionsnetz geladen: %s (%s)", model_dir, ", ".join(self.classifier.classes))

    def step(self, data: dict) -> dict:
        feats = data.get("features")
        if not feats or feats.get("ts_ns") == self._last_ts:
            # Kein neuer Frame: Zustand halten, aber den Klick nicht doppelt melden.
            return {"locomotion": {**self._prev, "move_tap": 0, "event": None, "new": False}}
        self._last_ts = feats["ts_ns"]
        t0 = time.perf_counter_ns()
        cal = data.get("calibration") or {}
        calibrated = cal.get("state") == "done" and cal.get("result") is not None
        t_s = feats["ts_ns"] / 1e9
        if calibrated and cal.get("count") != self._cal_count:
            self._cal_count = cal["count"]
            self.ctrl.set_baseline(cal["result"]["head_baseline"], t_s)

        vel = feats.get("root_vel")
        self.ctrl.set_external_gate(bool(feats.get("turned")))  # gedreht (Projektil): kein Laufen
        out = self.ctrl.update(
            t_s,
            feats.get("head_offset", float("nan")),
            pose_ok=data.get("pose_status") == "ok" and bool(feats.get("valid")),
            calibrated=calibrated,
            ankle_lift=feats.get("ankle_lift", 0.0),
            root_vel_y=float(vel[1]) if vel is not None else 0.0,
        )
        stage_ms = (time.perf_counter_ns() - t0) / 1e6  # ohne Netz, das zählt als eigene Stufe
        action = None
        if self.classifier is not None:
            action = self._classify(t_s, feats, cal, calibrated)
        if self.confirm is not None:
            self.confirm.update(out, action["probs"]["lean"] if action else 0.0)
        loc = out.to_dict()
        now = time.perf_counter_ns()
        loc.update(
            facing=int(feats.get("facing", 1)),
            ts_ns=int(feats["ts_ns"]),
            frame_idx=int(feats.get("frame_idx", -1)),
            decision_ts_ns=now,
            latency_ms=(now - int(feats["ts_ns"])) / 1e6,
            stage_ms=stage_ms,
            enter_threshold=self.ctrl.cfg.enter_threshold,
            exit_threshold=self.ctrl.cfg.exit_threshold,
            early_press=self.ctrl.cfg.early_press,
            new=True,
        )
        if self.check is not None:
            was_finished = self.check.finished
            if self.check.update(t_s, loc):
                self.beeper.beep(1200, 120, times=3 if self.check.finished else 1)
            if self.check.finished and not was_finished:
                self.ctrl.reset()
                self._check_done_t = t_s
            # Zusammenfassung 8 s zeigen, danach normale Live-Ansicht
            if self._check_done_t is None or t_s - self._check_done_t < 8.0:
                loc["check"] = self.check.status(t_s)
        out = {"locomotion": loc}
        if self.classifier is not None:
            out["action"] = action
        if self.game is not None:
            ok = data.get("pose_status") == "ok" and bool(feats.get("valid")) and calibrated
            loc["game"] = self._game_step(t_s, feats, action, loc, ok, data.get("pose"))
        self._prev = loc
        return out

    def _classify(self, t_s: float, feats: dict, cal: dict, calibrated: bool) -> dict | None:
        """Aktionsnetz + Regel „gedreht“ (``resolve_action``); erst nach der Kalibrierung
        (Kopf-Baseline wie im Training)."""
        from posefighter.core.action import resolve_action

        if not calibrated:
            self.classifier.reset()
            return None
        t0 = time.perf_counter_ns()
        res = self.classifier.update(t_s * 1000.0, feats, cal["result"].get("head_baseline", 0.0))
        res["action"] = resolve_action(
            res["label"], bool(feats.get("turned")), bool(feats.get("push"))
        )
        res["stage_ms"] = (time.perf_counter_ns() - t0) / 1e6
        res["ts_ns"] = int(feats["ts_ns"])
        return res

    def stop(self, data: dict) -> dict:
        self._close_game()
        return {}
