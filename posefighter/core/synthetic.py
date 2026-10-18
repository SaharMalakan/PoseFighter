"""Synthetische Posen und Bewegungsabläufe – für Tests und Replay-Demos ohne Kamera.

Koordinaten wie MediaPipe: normiert auf das **ungespiegelte** Bild (16:9), anatomisch rechts
= kleineres x (die Person schaut zur Kamera). Die Bewegungen sind grob, aber in den Größen
realistisch, die die Laufsteuerung und das Gating betreffen (Kopfversatz, Knöchelhub,
vertikale Hüftgeschwindigkeit).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from posefighter.core import landmarks as L

ASPECT = 16 / 9

_STAND: dict[int, tuple[float, float]] = {
    L.NOSE: (0.500, 0.180),
    1: (0.495, 0.170),
    2: (0.490, 0.168),
    3: (0.485, 0.170),
    4: (0.505, 0.170),
    5: (0.510, 0.168),
    6: (0.515, 0.170),
    L.LEFT_EAR: (0.520, 0.180),
    L.RIGHT_EAR: (0.480, 0.180),
    9: (0.495, 0.200),
    10: (0.505, 0.200),
    L.LEFT_SHOULDER: (0.545, 0.280),
    L.RIGHT_SHOULDER: (0.455, 0.280),
    L.LEFT_ELBOW: (0.560, 0.400),
    L.RIGHT_ELBOW: (0.440, 0.400),
    L.LEFT_WRIST: (0.565, 0.500),
    L.RIGHT_WRIST: (0.435, 0.500),
    17: (0.567, 0.520),
    18: (0.433, 0.520),
    19: (0.566, 0.525),
    20: (0.434, 0.525),
    21: (0.562, 0.515),
    22: (0.438, 0.515),
    L.LEFT_HIP: (0.530, 0.560),
    L.RIGHT_HIP: (0.470, 0.560),
    L.LEFT_KNEE: (0.533, 0.720),
    L.RIGHT_KNEE: (0.467, 0.720),
    L.LEFT_ANKLE: (0.535, 0.880),
    L.RIGHT_ANKLE: (0.465, 0.880),
    L.LEFT_HEEL: (0.533, 0.900),
    L.RIGHT_HEEL: (0.467, 0.900),
    L.LEFT_FOOT: (0.545, 0.910),
    L.RIGHT_FOOT: (0.455, 0.910),
}
FACE = tuple(range(0, 11))
TORSO_LEN = float(np.hypot(0.0, 0.56 - 0.28))  # Rumpflänge der Standpose in Bildhöhen


def standing_pose(
    dx: float = 0.0, dy: float = 0.0, scale: float = 1.0, visibility: float = 0.95
) -> np.ndarray:
    """``float32[33, 5]`` Standpose, verschoben/skaliert um die Hüftmitte (0.5, 0.56)."""
    lm = np.zeros((33, 5), np.float32)
    for i, (x, y) in _STAND.items():
        lm[i, 0] = 0.5 + (x - 0.5) * scale + dx
        lm[i, 1] = 0.56 + (y - 0.56) * scale + dy
    lm[:, 3] = visibility
    lm[:, 4] = visibility
    return lm


def lean(lm: np.ndarray, amount: float, direction: int) -> np.ndarray:
    """Kopf (und etwas Oberkörper) seitlich neigen.

    ``amount`` in Rumpflängen (Kopfversatz relativ zur Hüfte), ``direction`` = +1 nach rechts
    bzw. −1 nach links **im gespiegelten Anzeigebild** (= aus Sicht der Person).
    """
    out = lm.copy()
    dx = -direction * amount * TORSO_LEN / ASPECT  # gespiegelt rechts = ungespiegelt kleineres x
    out[list(FACE), 0] += dx
    out[[L.LEFT_SHOULDER, L.RIGHT_SHOULDER], 0] += 0.4 * dx
    out[[L.LEFT_ELBOW, L.RIGHT_ELBOW, *range(15, 23)], 0] += 0.3 * dx
    return out


def _bump(u: float) -> float:
    """Glatte Rampe 0 → 1 → 0 über u ∈ [0, 1] mit Plateau (Anstieg/Abfall je 25 %)."""
    if u <= 0 or u >= 1:
        return 0.0
    if u < 0.25:
        return 0.5 - 0.5 * np.cos(np.pi * u / 0.25)
    if u > 0.75:
        return 0.5 - 0.5 * np.cos(np.pi * (1 - u) / 0.25)
    return 1.0


@dataclass
class Segment:
    """Abschnitt eines synthetischen Ablaufs."""

    kind: str  # stand | lean | punch | jump | kick | absent
    duration_s: float
    direction: int = 1
    amount: float = 0.5


def frames(
    segments: list[Segment], fps: float = 30.0, noise: float = 0.0015, seed: int = 0
) -> Iterator[tuple[str, np.ndarray | None]]:
    """Erzeugt ``(art, lm_img)`` pro Frame; bei Abwesenheit ist ``lm_img`` ``None``."""
    rng = np.random.default_rng(seed)
    for seg in segments:
        n = max(1, round(seg.duration_s * fps))
        for i in range(n):
            u = (i + 0.5) / n
            if seg.kind == "absent":
                yield seg.kind, None
                continue
            lm = standing_pose()
            if seg.kind == "lean":
                lm = lean(lm, seg.amount * _bump(u), seg.direction)
            elif seg.kind == "punch":  # rechte Hand schnell nach vorne/innen auf Schulterhöhe
                k = _bump(u)
                lm[[L.RIGHT_WRIST, 18, 20, 22], 0] += 0.06 * k
                lm[[L.RIGHT_WRIST, 18, 20, 22], 1] -= 0.20 * k
                lm[L.RIGHT_ELBOW, 0] += 0.02 * k
                lm[L.RIGHT_ELBOW, 1] -= 0.10 * k
            elif seg.kind == "jump":  # Parabel nach oben
                lm[:, 1] -= 0.10 * 4 * u * (1 - u)
            elif seg.kind == "kick":  # linkes Bein hoch, Oberkörper kippt zur Seite
                k = _bump(u)
                lm[[L.LEFT_KNEE], 1] -= 0.12 * k
                lm[[L.LEFT_ANKLE, L.LEFT_HEEL, L.LEFT_FOOT], 1] -= 0.25 * k
                lm[[L.LEFT_ANKLE, L.LEFT_HEEL, L.LEFT_FOOT], 0] += 0.08 * k
                lm = lean(lm, 0.45 * k, direction=-1)
            lm[:, :2] += rng.normal(0.0, noise, (33, 2)).astype(np.float32)
            yield seg.kind, lm


DEMO_SEGMENTS: list[Segment] = [
    Segment("stand", 3.0),
    Segment("lean", 0.25, direction=+1),  # kurz rechts → Klick
    Segment("stand", 1.0),
    Segment("lean", 1.6, direction=-1),  # lang links → Halten
    Segment("stand", 1.0),
    Segment("punch", 0.5),
    Segment("stand", 1.0),
    Segment("jump", 0.6),
    Segment("stand", 1.0),
    Segment("kick", 0.8),
    Segment("stand", 1.0),
    Segment("absent", 4.0),  # Besucherwechsel → Neukalibrierung
    Segment("stand", 3.0),
    Segment("lean", 0.25, direction=-1),
    Segment("stand", 1.0),
]
