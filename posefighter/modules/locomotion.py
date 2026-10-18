"""SignalHub-Modul ``locomotionModule``: dünne Hülle um :class:`HeadLeanController`.

Läuft für die konfigurierte Referenz (``locomotion.reference``) und zusätzlich als „Schatten“
für die andere Referenz – nur zum Vergleich im Debug-Canvas (``*_alt``-Felder).
"""

from __future__ import annotations

import time

from SignalHub import Module

from posefighter.config import cfg_get
from posefighter.core.locomotion import CALIBRATING, HeadLeanController, LocomotionConfig


class LocomotionModule(Module):
    """Gibt ``locomotion`` aus: ``move_hold``/``move_tap``, Zustand, Offset, Latenz."""

    def __init__(self) -> None:
        super().__init__(
            inputSignals=["config", "features", "pose_status", "calibration"],
            outputSchema={"type": "object", "properties": {"locomotion": {"type": "object"}}},
            name="Locomotion Module",
        )
        self.main: HeadLeanController | None = None
        self.alt: HeadLeanController | None = None
        self.reference = "hip"
        self._last_ts: int | None = None
        self._cal_count = -1
        self._prev: dict = {}

    def start(self, data: dict) -> dict:
        loco_cfg = cfg_get(data["config"], "locomotion", {})
        cfg = LocomotionConfig.from_dict(loco_cfg)
        self.reference = cfg.reference
        other = "shoulder" if cfg.reference == "hip" else "hip"
        self.main = HeadLeanController(cfg)
        self.alt = HeadLeanController(LocomotionConfig.from_dict(loco_cfg, reference=other))
        self._prev = {
            "move_hold": 0,
            "move_tap": 0,
            "state": CALIBRATING,
            "reference": self.reference,
            "new": False,
        }
        return {"locomotion": self._prev}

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
            res = cal["result"]
            for ctrl in (self.main, self.alt):
                key = f"head_baseline_{ctrl.cfg.reference}"
                ctrl.set_baseline(res[key], t_s)

        pose_ok = data.get("pose_status") == "ok" and bool(feats.get("valid"))
        vel = feats.get("root_vel")
        vel_y = float(vel[1]) if vel is not None else 0.0
        outs = {}
        for name, ctrl in (("main", self.main), ("alt", self.alt)):
            outs[name] = ctrl.update(
                t_s,
                feats.get(f"head_offset_{ctrl.cfg.reference}", float("nan")),
                pose_ok=pose_ok,
                calibrated=calibrated,
                ankle_lift=feats.get("ankle_lift", 0.0),
                root_vel_y=vel_y,
            )
        loc = outs["main"].to_dict()
        now = time.perf_counter_ns()
        loc.update(
            reference=self.reference,
            reference_alt=self.alt.cfg.reference,
            offset_alt=outs["alt"].offset,
            state_alt=outs["alt"].state,
            event_alt=outs["alt"].event,
            move_hold_alt=outs["alt"].move_hold,
            ts_ns=int(feats["ts_ns"]),
            frame_idx=int(feats.get("frame_idx", -1)),
            decision_ts_ns=now,
            latency_ms=(now - int(feats["ts_ns"])) / 1e6,
            stage_ms=(now - t0) / 1e6,
            enter_threshold=self.main.cfg.enter_threshold,
            exit_threshold=self.main.cfg.exit_threshold,
            early_press=self.main.cfg.early_press,
            new=True,
        )
        self._prev = loc
        return {"locomotion": loc}

    def stop(self, data: dict) -> dict:
        return {}
