"""Synthetische Posen und Bewegungsabläufe – für Tests und Replay-Demos ohne Kamera.

Ein einfaches Körpermodell im Körperframe (vor, links, oben; relativ zur Hüftmitte, in
Bildhöhen) wird mit einem Drehwinkel ins **ungespiegelte** Kamerabild projiziert (16:9,
Koordinaten wie MediaPipe):

- ``yaw_deg = 0``: Profil, Blick nach rechts (+x) – Standardansicht mit seitlicher Kamera
- ``yaw_deg = 180``: Profil, Blick nach links
- ``yaw_deg = 90``: frontal, Gesicht zur Kamera

Die Bewegungen sind grob, aber in den Größen realistisch, die Laufsteuerung, Gating und
Segmentierung betreffen (Kopfversatz, Knöchelhub, vertikale Hüftgeschwindigkeit).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from posefighter.core import landmarks as L

ASPECT = 16 / 9
HIP = (0.5, 0.56)  # Hüftmitte im Bild (normiert)
TORSO_LEN = 0.28  # Rumpflänge in Bildhöhen (Schultern 0,28 über der Hüfte)
HEAD_HEIGHT, SHOULDER_HEIGHT = 0.38, 0.28

# Standpose im Körperframe: (vor, links, oben) relativ zur Hüftmitte, in Bildhöhen
_STAND: dict[int, tuple[float, float, float]] = {
    L.NOSE: (0.055, 0.0, 0.38),
    1: (0.045, 0.012, 0.392),  # Augen (innen, Mitte, außen)
    2: (0.042, 0.020, 0.392),
    3: (0.038, 0.028, 0.390),
    4: (0.045, -0.012, 0.392),
    5: (0.042, -0.020, 0.392),
    6: (0.038, -0.028, 0.390),
    L.LEFT_EAR: (0.0, 0.036, 0.38),
    L.RIGHT_EAR: (0.0, -0.036, 0.38),
    9: (0.045, 0.012, 0.36),  # Mund
    10: (0.045, -0.012, 0.36),
    L.LEFT_SHOULDER: (0.0, 0.11, 0.28),  # Schulterbreite frontal 0,79 Rumpflängen (echt 0,7–0,9)
    L.RIGHT_SHOULDER: (0.0, -0.11, 0.28),
    L.LEFT_ELBOW: (0.0, 0.13, 0.16),
    L.RIGHT_ELBOW: (0.0, -0.13, 0.16),
    L.LEFT_WRIST: (0.02, 0.14, 0.06),
    L.RIGHT_WRIST: (0.02, -0.14, 0.06),
    17: (0.025, 0.145, 0.04),  # Hand: kleiner Finger, Zeigefinger, Daumen
    18: (0.025, -0.145, 0.04),
    19: (0.03, 0.143, 0.035),
    20: (0.03, -0.143, 0.035),
    21: (0.03, 0.135, 0.045),
    22: (0.03, -0.135, 0.045),
    L.LEFT_HIP: (0.0, 0.053, 0.0),
    L.RIGHT_HIP: (0.0, -0.053, 0.0),
    L.LEFT_KNEE: (0.015, 0.059, -0.16),
    L.RIGHT_KNEE: (0.015, -0.059, -0.16),
    L.LEFT_ANKLE: (0.0, 0.062, -0.32),
    L.RIGHT_ANKLE: (0.0, -0.062, -0.32),
    L.LEFT_HEEL: (-0.03, 0.059, -0.34),
    L.RIGHT_HEEL: (-0.03, -0.059, -0.34),
    L.LEFT_FOOT: (0.09, 0.08, -0.35),
    L.RIGHT_FOOT: (0.09, -0.08, -0.35),
}
_BODY = np.array([_STAND[i] for i in range(L.NUM_LANDMARKS)])
FACE = list(range(0, 11))
ARMS = list(range(11, 23))  # Schultern, Ellbogen, Hände


def _lean(body: np.ndarray, amount: float) -> np.ndarray:
    """Oberkörper um die Hüfte kippen: Kopf um ``amount`` Rumpflängen vor (+) bzw. zurück (−),
    Schultern und Arme anteilig zu ihrer Höhe (die Arme hängen an den Schultern)."""
    out = body.copy()
    out[FACE, 0] += amount * TORSO_LEN
    out[ARMS, 0] += amount * TORSO_LEN * SHOULDER_HEIGHT / HEAD_HEIGHT
    return out


def project(
    body: np.ndarray,
    yaw_deg: float = 0.0,
    dx: float = 0.0,
    dy: float = 0.0,
    scale: float = 1.0,
    visibility: float = 0.95,
) -> np.ndarray:
    """``float32[33, 5]`` ungespiegelte Bildkoordinaten aus dem Körperframe ``[33, 3]``.

    ``yaw_deg`` siehe Moduldoku; ``dx``/``dy`` verschieben, ``scale`` skaliert um die Hüftmitte.
    """
    yaw = np.radians(yaw_deg)
    x = body[:, 0] * np.cos(yaw) + body[:, 1] * np.sin(yaw)  # in Bildhöhen
    lm = np.zeros((L.NUM_LANDMARKS, 5), np.float32)
    lm[:, 0] = HIP[0] + dx + scale * x / ASPECT
    lm[:, 1] = HIP[1] + dy - scale * body[:, 2]
    lm[:, 3] = visibility
    lm[:, 4] = visibility
    return lm


def standing_pose(
    dx: float = 0.0,
    dy: float = 0.0,
    scale: float = 1.0,
    visibility: float = 0.95,
    yaw_deg: float = 0.0,
    lean: float = 0.0,
) -> np.ndarray:
    """``float32[33, 5]`` Standpose, standardmäßig im Profil mit Blick nach rechts.

    ``lean``: Kopfversatz in Rumpflängen (+ vorgelehnt, − zurückgelehnt).
    """
    return project(_lean(_BODY, lean), yaw_deg, dx, dy, scale, visibility)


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

    kind: str  # stand | lean | punch | jump | kick | turn | absent
    duration_s: float
    direction: int = 1  # lean: +1 vor, −1 zurück
    amount: float = 0.5  # lean: Kopfversatz in Rumpflängen


def frames(
    segments: list[Segment],
    fps: float = 30.0,
    noise: float = 0.0015,
    seed: int = 0,
    yaw_deg: float = 0.0,
) -> Iterator[tuple[str, np.ndarray | None]]:
    """Erzeugt ``(art, lm_img)`` pro Frame; bei Abwesenheit ist ``lm_img`` ``None``.

    ``turn`` dreht die Person um 180° (über frontal) – danach schaut sie in die Gegenrichtung.
    """
    rng = np.random.default_rng(seed)
    for seg in segments:
        n = max(1, round(seg.duration_s * fps))
        for i in range(n):
            u = (i + 0.5) / n
            if seg.kind == "absent":
                yield seg.kind, None
                continue
            body, yaw = _BODY.copy(), yaw_deg
            if seg.kind == "lean":
                body = _lean(body, seg.direction * seg.amount * _bump(u))
            elif seg.kind == "punch":  # rechte Hand schnell nach vorne auf Schulterhöhe
                k = _bump(u)
                body[[L.RIGHT_WRIST, 18, 20, 22]] += (0.20 * k, 0.0, 0.21 * k)
                body[L.RIGHT_ELBOW] += (0.10 * k, 0.0, 0.11 * k)
            elif seg.kind == "jump":  # Parabel nach oben
                body[:, 2] += 0.10 * 4 * u * (1 - u)
            elif seg.kind == "kick":  # linkes Bein nach vorne oben, Oberkörper kippt zurück
                k = _bump(u)
                body[L.LEFT_KNEE] += (0.12 * k, 0.0, 0.12 * k)
                body[[L.LEFT_ANKLE, L.LEFT_HEEL, L.LEFT_FOOT]] += (0.25 * k, 0.0, 0.22 * k)
                body = _lean(body, -0.45 * k)
            elif seg.kind == "turn":
                yaw += 180.0 * (0.5 - 0.5 * np.cos(np.pi * u))
            lm = project(body, yaw)
            lm[:, :2] += rng.normal(0.0, noise, (L.NUM_LANDMARKS, 2)).astype(np.float32)
            yield seg.kind, lm
        if seg.kind == "turn":
            yaw_deg += 180.0


DEMO_SEGMENTS: list[Segment] = [
    Segment("stand", 3.0),  # Kalibrierung
    Segment("lean", 0.25, direction=+1),  # kurz vor → Klick
    Segment("stand", 1.0),
    Segment("lean", 1.6, direction=-1),  # lang zurück → Halten
    Segment("stand", 1.0),
    Segment("punch", 0.5),
    Segment("stand", 1.0),
    Segment("jump", 0.6),
    Segment("stand", 1.0),
    Segment("kick", 0.8),
    Segment("stand", 1.0),
    Segment("turn", 1.0),  # Seitenwechsel im Spiel → Person dreht sich mit um
    Segment("stand", 1.0),
    Segment("lean", 0.25, direction=+1),  # kurz vor – jetzt in die andere Bildrichtung
    Segment("stand", 1.0),
    Segment("absent", 4.0),  # Besucherwechsel → Neukalibrierung
    Segment("stand", 3.0),
    Segment("lean", 0.25, direction=-1),  # kurz zurück
    Segment("stand", 1.0),
]
