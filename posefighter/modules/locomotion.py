"""SignalHub-Modul ``locomotionModule``: dünne Hülle um :class:`HeadLeanController` und (live,
falls trainiert) das Aktionsnetz :class:`~posefighter.core.action.ActionClassifier`."""

from __future__ import annotations

import logging
import time

from SignalHub import Module

from posefighter.config import cfg_get
from posefighter.core.collector import Beeper
from posefighter.core.locomotion import (
    CALIBRATING,
    HeadLeanController,
    LeanCheck,
    LocomotionConfig,
)
from posefighter.paths import resolve_path

log = logging.getLogger(__name__)


class LocomotionModule(Module):
    """Gibt ``locomotion`` aus: ``move_hold``/``move_tap`` (+1 vor, −1 zurück), Blickrichtung
    ``facing`` (für die Bildschirmrichtung), Zustand, Offset, Latenz."""

    def __init__(self) -> None:
        super().__init__(
            inputSignals=["config", "features", "pose_status", "calibration"],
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
        self.classifier = None  # Aktionsnetz (nur live, wenn models/action existiert)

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
        if cfg_get(cfg, "app", "live") == "live":
            self.check = LeanCheck.load(cfg_get(cfg, "check.protocol", "protocols/check.yml"))
            self.beeper = Beeper(bool(cfg_get(cfg, "collect.beep", True)))
            self._prev["check"] = self.check.status()
            self._load_classifier(cfg)
        return {"locomotion": self._prev, "action": None}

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
        loc = out.to_dict()
        now = time.perf_counter_ns()
        loc.update(
            facing=int(feats.get("facing", 1)),
            ts_ns=int(feats["ts_ns"]),
            frame_idx=int(feats.get("frame_idx", -1)),
            decision_ts_ns=now,
            latency_ms=(now - int(feats["ts_ns"])) / 1e6,
            stage_ms=(now - t0) / 1e6,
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
        self._prev = loc
        out = {"locomotion": loc}
        if self.classifier is not None:
            out["action"] = self._classify(t_s, feats, cal, calibrated)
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
        return {}
