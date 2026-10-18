"""Glättung: One-Euro-Filter (Casiez et al., CHI 2012) und exponentieller gleitender Mittelwert.

Beide arbeiten elementweise auf Skalaren oder numpy-Arrays (z. B. alle Landmarks auf einmal)
und nutzen die **Capture-Zeitstempel** (Sekunden), nicht die Wanduhr – so ist das Replay
deterministisch. NaN-Eingaben (Landmark unsichtbar) ergeben NaN, ohne den Zustand zu
zerstören; nach einer längeren Lücke (``max_gap_s``) wird neu initialisiert.
"""

from __future__ import annotations

import math

import numpy as np


def _alpha(dt: float, cutoff: np.ndarray | float) -> np.ndarray | float:
    tau = 1.0 / (2.0 * math.pi * np.asarray(cutoff, dtype=np.float64))
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Adaptiver Tiefpass: wenig Zittern im Stand, wenig Verzögerung bei schneller Bewegung.

    ``min_cutoff`` (Hz) bestimmt die Glättung bei Stillstand, ``beta`` wie stark die
    Grenzfrequenz mit der Geschwindigkeit steigt, ``d_cutoff`` glättet die Ableitung.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
        max_gap_s: float = 0.5,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.max_gap_s = float(max_gap_s)
        self.reset()

    @classmethod
    def from_dict(cls, d: dict | None, **overrides) -> OneEuroFilter:
        d = {**(d or {}), **overrides}
        return cls(
            min_cutoff=d.get("min_cutoff", 1.0),
            beta=d.get("beta", 0.0),
            d_cutoff=d.get("d_cutoff", 1.0),
            max_gap_s=d.get("max_gap_s", 0.5),
        )

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def __call__(self, x: float | np.ndarray, t_s: float) -> float | np.ndarray:
        scalar = np.ndim(x) == 0
        xa = np.array(x, dtype=np.float64)
        if self._x is None or self._t is None or (t_s - self._t) > self.max_gap_s:
            self._x = xa.copy()
            self._dx = np.zeros_like(xa)
            self._t = float(t_s)
            return float(xa) if scalar else xa.copy()
        dt = float(t_s) - self._t
        if dt <= 0:  # gleicher Zeitstempel: kein neues Bild
            out = np.where(np.isfinite(xa), self._x, np.nan)
            return float(out) if scalar else out
        self._t = float(t_s)

        valid = np.isfinite(xa)
        fresh = valid & ~np.isfinite(self._x)  # Wert war NaN, ist jetzt wieder da
        cont = valid & ~fresh
        with np.errstate(invalid="ignore"):
            dx = (xa - self._x) / dt
            a_d = _alpha(dt, self.d_cutoff)
            dx_hat = np.where(cont, a_d * dx + (1 - a_d) * self._dx, np.where(fresh, 0.0, self._dx))
            cutoff = self.min_cutoff + self.beta * np.abs(np.nan_to_num(dx_hat))
            a = _alpha(dt, cutoff)
            x_hat = np.where(cont, a * xa + (1 - a) * self._x, np.where(fresh, xa, self._x))
        self._x, self._dx = x_hat, dx_hat
        out = np.where(valid, x_hat, np.nan)
        return float(out) if scalar else out


class Ema:
    """Exponentieller gleitender Mittelwert; ``alpha`` gilt pro Bild bei ``ref_fps``.

    Mit ``t_s`` wird ``alpha`` auf den tatsächlichen Bildabstand umgerechnet
    (``1 - (1 - alpha)^(dt * ref_fps)``), damit das Verhalten nicht von der FPS abhängt.
    """

    def __init__(self, alpha: float, ref_fps: float = 30.0) -> None:
        self.alpha = float(alpha)
        self.ref_fps = float(ref_fps)
        self.value: float | None = None
        self._t: float | None = None

    def reset(self, value: float | None = None, t_s: float | None = None) -> None:
        self.value = value
        self._t = t_s

    def update(self, x: float, t_s: float | None = None) -> float:
        if not np.isfinite(x):
            return self.value if self.value is not None else float("nan")
        if self.value is None:
            self.value = float(x)
            self._t = t_s
            return self.value
        a = self.alpha
        if t_s is not None and self._t is not None:
            dt = max(0.0, t_s - self._t)
            a = 1.0 - (1.0 - self.alpha) ** (dt * self.ref_fps)
        if t_s is not None:
            self._t = t_s
        self.value += a * (float(x) - self.value)
        return self.value
