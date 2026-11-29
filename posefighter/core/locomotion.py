"""Laufen per Vor-/Zurücklehnen („Head Lean“) – regelbasiert, nicht durch das Netz.

Die Kamera steht seitlich, die Person im Profil. Gemessen wird der Kopfversatz zur Hüfte in
Blickrichtung (``features.head_offset``): vorlehnen = +1 (vor), zurücklehnen = −1 (zurück).
Kurz lehnen und zurück = **Klick** (``move_tap`` für genau einen Frame), gelehnt halten =
**durchgehend laufen** (``move_hold``). Welche Bildschirmrichtung das ist, hängt von der
Blickrichtung ab: :func:`screen_direction`.

Zustandsautomat mit Hysterese pro Richtung::

    NEUTRAL --|d| > enter--> PENDING(dir) --zurück vor hold_after_s--> Klick, NEUTRAL
                                  |
                                  +--nach hold_after_s noch gelehnt--> HOLD(dir)
    HOLD --|d| < exit--> NEUTRAL (kein zusätzlicher Klick)

``d`` = Kopfversatz minus persönliche Baseline (in Rumpflängen), One-Euro-geglättet.
Alle Zeiten kommen aus den Capture-Zeitstempeln → im Replay identisch zum Live-Lauf.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np

from posefighter.core.filters import Ema, OneEuroFilter

NEUTRAL, PENDING, HOLD, GATED, CALIBRATING = "neutral", "pending", "hold", "gated", "calibrating"


@dataclass
class LocomotionConfig:
    """Abschnitt ``locomotion`` in config.yml (``gate`` als verschachteltes Dict)."""

    mode: str = "head_lean"
    enter_threshold: float = 0.30
    exit_threshold: float = 0.18
    hold_after_s: float = 0.30
    tap_press_ms: float = 80.0
    min_tap_gap_s: float = 0.10
    early_press: bool = False
    baseline_ema_alpha: float = 0.01
    one_euro: dict[str, float] = field(
        default_factory=lambda: {"min_cutoff": 1.0, "beta": 0.3, "d_cutoff": 1.0}
    )
    gate_ankle_lift: float = 0.35
    gate_root_vel_y: float = 1.5
    gate_release_s: float = 0.25

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> LocomotionConfig:
        d = dict(d or {})
        gate = d.pop("gate", None) or {}
        values: dict[str, Any] = {}
        if "ankle_lift" in gate:
            values["gate_ankle_lift"] = gate["ankle_lift"]
        if "root_vel_y" in gate:
            values["gate_root_vel_y"] = gate["root_vel_y"]
        if "release_s" in gate:
            values["gate_release_s"] = gate["release_s"]
        known = {f.name for f in fields(cls)}
        values.update({k: v for k, v in d.items() if k in known and v is not None})
        return cls(**values)


@dataclass
class LocomotionOutput:
    """Ergebnis eines Frames."""

    move_hold: int = 0  # +1 vor / −1 zurück / 0: durchgehend (gehaltenes Steuerkreuz)
    move_tap: int = 0  # +1/−1/0: Ereignis für genau einen Frame (Controller drückt tap_press_ms)
    state: str = NEUTRAL
    offset: float = float("nan")  # geglättetes d (ohne Baseline), Rumpflängen
    raw_offset: float = float("nan")  # ungeglättetes d
    lean_duration_s: float = 0.0
    direction: int = 0  # Richtung des laufenden Lehnens (PENDING/HOLD)
    event: str | None = None  # tap | hold_start | hold_end | cancel – für HUD/Statistik
    gate_active: bool = False
    baseline: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sign(x: float) -> int:
    return 1 if x > 0 else -1


def screen_direction(direction: int, facing: int, mirror: bool = True) -> int:
    """vor/zurück (+1/−1) → rechts/links (+1/−1) im Anzeigebild.

    ``facing`` ist die Blickrichtung im ungespiegelten Kamerabild (``features.facing``). Die
    gespiegelte Anzeige stimmt mit den Richtungen auf dem Spielbildschirm überein, wenn die
    Kamera neben dem Bildschirm steht – so drückt Teil 3 das Steuerkreuz (Spiegelprinzip,
    siehe docs/entscheidungen.md).
    """
    return int(direction) * int(facing) * (-1 if mirror else 1)


class HeadLeanController:
    """Zustandsautomat für Klick/Halten per Vor-/Zurücklehnen."""

    def __init__(self, cfg: LocomotionConfig | None = None) -> None:
        self.cfg = cfg or LocomotionConfig()
        self._filter = OneEuroFilter.from_dict(self.cfg.one_euro)
        self._baseline = Ema(self.cfg.baseline_ema_alpha)
        self._baseline.reset(0.0)
        self._external_gate = False
        self.reset()

    # ------------------------------------------------------------------ Steuerung von außen

    def set_external_gate(self, active: bool) -> None:
        """Sperre von außen, z. B. in Teil 3 durch das Netz während eines erkannten Tritts."""
        self._external_gate = bool(active)

    def set_baseline(self, baseline: float, t_s: float | None = None) -> None:
        """Persönliche Ausgangsposition (aus der Kalibrierung) übernehmen."""
        self._baseline.reset(float(baseline), t_s)
        self.reset()

    @property
    def baseline(self) -> float:
        return float(self._baseline.value or 0.0)

    def reset(self) -> None:
        """Automat zurücksetzen (keine Ausgabe, kein Klick)."""
        self.state = NEUTRAL
        self.direction = 0
        self._t0 = 0.0
        self._gate_until = -1.0
        self._last_tap_t = -1e9
        self._press_until = -1.0
        self._press_dir = 0
        self._filter.reset()

    # ------------------------------------------------------------------ Hauptschleife

    def update(
        self,
        t_s: float,
        head_offset: float,
        pose_ok: bool = True,
        calibrated: bool = True,
        ankle_lift: float = 0.0,
        root_vel_y: float = 0.0,
    ) -> LocomotionOutput:
        """Ein Frame. ``head_offset`` in Rumpflängen (in Blickrichtung, ohne Baseline)."""
        cfg = self.cfg
        if cfg.mode == "off":
            self.reset()
            return LocomotionOutput(baseline=self.baseline)
        if not calibrated:
            self.reset()
            return LocomotionOutput(state=CALIBRATING, baseline=self.baseline)
        if not pose_ok or head_offset is None or not np.isfinite(head_offset):
            # Sicherheit: bei Tracking-Verlust sofort stehen bleiben, keine Klicks.
            self.reset()
            return LocomotionOutput(baseline=self.baseline)

        raw = float(head_offset) - self.baseline
        d = float(self._filter(raw, t_s))

        gate_now = (
            self._external_gate
            or (np.isfinite(ankle_lift) and ankle_lift > cfg.gate_ankle_lift)
            or (np.isfinite(root_vel_y) and abs(root_vel_y) > cfg.gate_root_vel_y)
        )
        if gate_now:
            self._gate_until = t_s + cfg.gate_release_s
        gated = gate_now or t_s < self._gate_until

        tap = 0
        event = None
        enter, exit_ = cfg.enter_threshold, cfg.exit_threshold

        if self.state == NEUTRAL:
            if abs(d) > enter and not gated:
                self._start_pending(_sign(d), t_s)
            elif abs(d) < exit_ and not gated:
                # Haltungsdrift ausgleichen – nur in der Ausgangsposition, damit ein
                # gehaltenes Lehnen nicht „wegkalibriert“ wird.
                self._baseline.update(float(head_offset), t_s)
        elif self.state == PENDING:
            if gated:
                event = "cancel"  # Tritt/Sprung/Ducken: war keine Laufbewegung
                self.state, self.direction = NEUTRAL, 0
                self._press_until = -1.0
            elif abs(d) > enter and _sign(d) == -self.direction:
                tap, event = self._finish_tap(t_s)  # direkt über die Mitte: altes Lehnen = Klick
                self._start_pending(_sign(d), t_s)
            elif abs(d) < exit_:
                tap, event = self._finish_tap(t_s)
                self.state, self.direction = NEUTRAL, 0
            elif t_s - self._t0 >= cfg.hold_after_s:
                self.state = HOLD
                event = "hold_start"
        elif self.state == HOLD:
            if abs(d) > enter and _sign(d) == -self.direction:
                event = "hold_end"
                if gated:
                    self.state, self.direction = NEUTRAL, 0
                else:
                    self._start_pending(_sign(d), t_s)
            elif abs(d) < exit_:
                event = "hold_end"
                self.state, self.direction = NEUTRAL, 0

        hold = self.direction if self.state == HOLD else 0
        if cfg.early_press:
            if self.state == PENDING:
                hold = self.direction  # sofort drücken
            elif t_s < self._press_until:
                hold = self._press_dir  # frühestens nach tap_press_ms loslassen
            tap = 0  # der Druck selbst ist der Klick
        duration = t_s - self._t0 if self.state in (PENDING, HOLD) else 0.0
        state = self.state if not (gated and self.state == NEUTRAL) else GATED
        return LocomotionOutput(
            move_hold=hold,
            move_tap=tap,
            state=state,
            offset=d,
            raw_offset=raw,
            lean_duration_s=duration,
            direction=self.direction,
            event=event,
            gate_active=gated,
            baseline=self.baseline,
        )

    # ------------------------------------------------------------------ intern

    def _start_pending(self, direction: int, t_s: float) -> None:
        self.state, self.direction, self._t0 = PENDING, direction, t_s
        if self.cfg.early_press:
            self._press_dir = direction
            self._press_until = t_s + self.cfg.tap_press_ms / 1000.0

    def _finish_tap(self, t_s: float) -> tuple[int, str | None]:
        """Klick am Ende eines kurzen Lehnens (entprellt über ``min_tap_gap_s``)."""
        if t_s - self._last_tap_t < self.cfg.min_tap_gap_s:
            return 0, None
        self._last_tap_t = t_s
        return self.direction, "tap"


# ------------------------------------------------------------------------------------------
# Geführter Check in der Live-Ansicht: Anweisung + Zähler, nur Anzeige und Zählen
# ------------------------------------------------------------------------------------------


@dataclass
class CheckStep:
    """Ein Schritt aus ``protocols/check.yml``."""

    text: str
    kind: str  # calibrate | tap | hold | quiet
    direction: int = 0  # tap/hold: +1 vor, −1 zurück
    count: int = 1
    hold_s: float = 2.0  # hold: so lange gelehnt halten
    duration_s: float = 5.0  # quiet: so lange ruhig stehen


class LeanCheck:
    """Zählt die Ereignisse des :class:`HeadLeanController` gegen eine Schrittliste.

    Passende Klicks/Halten zählen für den Schritt, alle anderen Klicks/Halte-Starts nach der
    Kalibrierung als Fehlauslösung. :meth:`update` gibt ``True`` zurück, wenn ein Schritt
    erreicht ist (für den Piepton)."""

    def __init__(self, steps: list[CheckStep]) -> None:
        self.steps = steps
        self.index = 0
        self.done = 0
        self.false = 0
        self.too_long = 0  # Klick-Schritt: in die richtige Richtung, aber gehalten
        self.results: list[dict[str, Any]] = []
        self._t_step: float | None = None
        self._holding = False

    @classmethod
    def load(cls, path: str) -> LeanCheck:
        import yaml

        from posefighter.paths import resolve_path

        with resolve_path(path).open(encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls([CheckStep(**s) for s in raw.get("steps", [])])

    @property
    def finished(self) -> bool:
        return self.index >= len(self.steps)

    @property
    def step(self) -> CheckStep | None:
        return None if self.finished else self.steps[self.index]

    def update(self, t_s: float, loco: dict[str, Any]) -> bool:
        """Ein neuer Frame mit dem ``locomotion``-Signal."""
        step = self.step
        if step is None:
            return False
        if self._t_step is None:
            self._t_step = t_s
        event = loco.get("event")
        if step.kind == "calibrate":
            return self._advance(t_s) if loco.get("state") != CALIBRATING else False
        if event == "tap":
            if step.kind == "tap" and int(loco.get("move_tap", 0)) == step.direction:
                self.done += 1
            else:
                self.false += 1
        elif event == "hold_start":
            direction = int(loco.get("direction", 0))
            if step.kind == "hold" and direction == step.direction:
                self._holding = True
            elif step.kind == "tap" and direction == step.direction:
                self.too_long += 1  # richtige Richtung, nur zu lange: Hinweis, kein Fehler
            else:
                self.false += 1
        elif event == "hold_end":
            self._holding = False  # zu früh losgelassen: zählt nicht, ist aber kein Fehler
        if (
            step.kind == "hold"
            and self._holding
            and float(loco.get("lean_duration_s", 0.0)) >= step.hold_s
        ):
            self._holding = False
            self.done += 1
        if step.kind == "quiet" and t_s - self._t_step >= step.duration_s:
            return self._advance(t_s)
        if step.kind in ("tap", "hold") and self.done >= step.count:
            return self._advance(t_s)
        return False

    def _advance(self, t_s: float) -> bool:
        step = self.steps[self.index]
        target = step.count if step.kind in ("tap", "hold") else 1
        done = self.done if step.kind in ("tap", "hold") else 1
        self.results.append({"text": step.text, "kind": step.kind, "done": done,
                             "target": target, "false": self.false})  # fmt: skip
        self.index += 1
        self.done = self.false = self.too_long = 0
        self._t_step = t_s
        self._holding = False
        return True

    def status(self, t_s: float | None = None) -> dict[str, Any]:
        """Signal für das Overlay: Anweisung, Zähler, am Ende die Zusammenfassung."""
        out: dict[str, Any] = {"step": self.index + 1, "steps": len(self.steps)}
        step = self.step
        if step is None:
            lean = [r for r in self.results if r["kind"] in ("tap", "hold")]
            ok = sum(r["done"] for r in lean)
            target = sum(r["target"] for r in lean)
            false = sum(r["false"] for r in self.results)
            out["summary"] = [f"Erkannt {ok}/{target}", f"Fehlauslösungen {false}"]
            return out
        out["text"] = step.text
        if step.kind in ("tap", "hold"):
            out["counter"] = f"{self.done}/{step.count}"
        elif step.kind == "quiet" and t_s is not None and self._t_step is not None:
            out["counter"] = f"noch {max(0.0, step.duration_s - (t_s - self._t_step)):.0f} s"
        out["false"] = self.false
        if self.too_long:
            out["hint"] = "Zu lange gelehnt (= Halten) – kurz lehnen und sofort zurück"
        return out
