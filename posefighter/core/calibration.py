"""Kalibrierung: Rumpflänge L0, Standhöhe der Hüfte und Kopf-Baseline aus ruhigem Stand.

Gebraucht von der Normalisierung (L0, Standhöhe) **und** der Laufsteuerung (Baseline des
Kopfversatzes) – deshalb ein eigenes Kernmodul (Abweichung vom Dateiplan, siehe
docs/entscheidungen.md). Startet automatisch, sobald eine Person vollständig im Bild ist,
und erneut nach Abwesenheit (Besucherwechsel auf der KI-Con). Die Person steht dabei seitlich
zur Kamera in ihrer **Kampfhaltung**: Echte Grundstellungen haben den Kopf 0,1–0,45 Rumpf-
längen vor der Hüfte; die Baseline muss diese Haltung enthalten, sonst liefe die Person beim
Spielen schon fast los. Die Baseline gilt in Blickrichtung und damit für beide Seiten.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from posefighter.core.normalization import Calibration, Measurement

WAITING, COLLECTING, DONE = "waiting", "collecting", "done"
HINT = "Seitlich zur Kamera in Kampfhaltung ruhig stehen"


@dataclass
class CalibrationConfig:
    """Abschnitt ``calibration`` in config.yml."""

    seconds: float = 2.0
    recalibrate_after_absence_s: float = 3.0
    # Grobe Bewegung: Hüftgeschwindigkeit pro Bild (Rumpflängen/s). Bewusst hoch, weil die
    # Bild-zu-Bild-Differenz durch Landmark-Zittern verrauscht ist (Ruhe prüft max_drift).
    max_velocity: float = 1.5
    max_drift: float = 0.2  # Hüfte darf so weit (Rumpflängen) vom Median der Sammlung abweichen
    max_head_spread: float = 0.08  # Streuung (MAD) des Kopfversatzes in Rumpflängen
    max_tilt: float = 0.35  # Rumpfneigung |dx/dy|: Kampfhaltung ja, vornübergebeugt nein
    min_frames: int = 10

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> CalibrationConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known and v is not None})


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x))))


class Calibrator:
    """Zustandsautomat ``waiting → collecting → done``; alle Zeiten aus Capture-Zeitstempeln."""

    def __init__(self, cfg: CalibrationConfig | None = None) -> None:
        self.cfg = cfg or CalibrationConfig()
        self.result: Calibration | None = None
        self.count = 0
        self.reset()

    def reset(self) -> None:
        """Neu kalibrieren (Ergebnis verwerfen)."""
        self.state = WAITING
        self.result = None
        self.message = HINT
        self._t0: float | None = None
        self._last_t = 0.0
        self._last_ok_t: float | None = None
        self._buf: list[tuple[float, float, float, bool]] = []
        self._hips: list[np.ndarray] = []

    @property
    def progress(self) -> float:
        if self.state == DONE:
            return 1.0
        if self.state != COLLECTING or self._t0 is None or not self._buf:
            return 0.0
        return float(min(1.0, (self._last_t - self._t0) / self.cfg.seconds))

    def _restart(self, t: float, message: str) -> None:
        self._t0 = t
        self._buf = []
        self._hips = []
        self.message = message

    def update(self, m: Measurement, pose_ok: bool) -> bool:
        """Verarbeitet einen Frame. ``True``, wenn sich das Ergebnis geändert hat."""
        t = m.t_s
        self._last_t = t
        if not pose_ok or not m.valid:
            if self.state == COLLECTING:
                self.state = WAITING
                self.message = "Bitte ganz ins Bild stellen"
            absent = (
                self._last_ok_t is not None
                and t - self._last_ok_t > self.cfg.recalibrate_after_absence_s
            )
            if self.state == DONE and absent:
                self.reset()
                self.message = f"Neue Person? {HINT}"
                return True
            return False

        self._last_ok_t = t
        if self.state == DONE:
            return False
        if self.state == WAITING:
            self.state = COLLECTING
            self._restart(t, HINT)
        moving = np.isfinite(m.speed) and m.speed > self.cfg.max_velocity
        drifted = bool(self._hips) and (
            np.linalg.norm(m.hip - np.median(self._hips, axis=0)) > self.cfg.max_drift * m.torso_len
        )
        if moving or drifted or m.tilt > self.cfg.max_tilt:
            self._restart(t, "Bitte ruhig stehen, nicht vorbeugen")
            return False
        self._buf.append((m.torso_len, m.hip_y, m.head_dx, m.profile))
        self._hips.append(m.hip)
        if t - self._t0 < self.cfg.seconds or len(self._buf) < self.cfg.min_frames:
            return False

        arr = np.asarray(self._buf, dtype=np.float64)
        torso = float(np.median(arr[:, 0]))
        # Profil über die Mehrheit der Frames: Echte Scores liegen oft knapp über der Schwelle.
        if arr[:, 3].mean() < 0.5:
            self._restart(t, "Bitte seitlich zur Kamera stellen")
            return False
        if _mad(arr[:, 2] / torso) > self.cfg.max_head_spread:
            self._restart(t, "Kopf bitte ruhig halten")
            return False
        self.result = Calibration(
            torso_len=torso,
            hip_y=float(np.median(arr[:, 1])),
            head_baseline=float(np.median(arr[:, 2]) / torso),
            facing=m.facing,
            ts_ns=m.ts_ns,
            n_frames=len(arr),
        )
        self.state = DONE
        self.count += 1
        self.message = "Kalibriert"
        return True

    def status(self) -> dict[str, Any]:
        """Signal ``calibration`` für Overlay, Laufsteuerung und Datenaufnahme."""
        return {
            "state": self.state,
            "progress": self.progress,
            "message": self.message,
            "count": self.count,
            "result": self.result.to_dict() if self.result else None,
        }
