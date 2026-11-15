"""MediaPipe-Pose-Landmarks: Indizes, Namen, Skelettkanten, Links-rechts-Paare, Teilmengen.

Alle Hilfsfunktionen sind vektorisiert und arbeiten auf Arrays der Form ``[..., 33, C]``
(z. B. ein Frame ``[33, 5]`` oder eine Sequenz ``[T, 33, 5]``). Spalten bei ``lm_img``:
x, y (normiert auf Bildbreite/-höhe), z, visibility, presence.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

NUM_LANDMARKS = 33

NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)
INDEX: dict[str, int] = {name: i for i, name in enumerate(NAMES)}

NOSE = 0
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30
LEFT_FOOT, RIGHT_FOOT = 31, 32

# Spalten in lm_img
X, Y, Z, VIS, PRES = 0, 1, 2, 3, 4

# Teilmengen
BODY: tuple[int, ...] = (NOSE, *range(11, 33))  # Gesichtspunkte 1..10 verworfen → 23 Gelenke
# Kopfmitte = Mitte der Ohren. Die Nase wandert mit, wenn die Person den Kopf zum Bildschirm
# dreht (Kamera seitlich), die Ohren kaum – sonst sähe ein Blick zum Bildschirm wie Lehnen aus.
HEAD: tuple[int, ...] = (LEFT_EAR, RIGHT_EAR)
JOINT_SETS: dict[str, tuple[int, ...]] = {"body": BODY, "all": tuple(range(NUM_LANDMARKS))}

# Schlüsselgelenke als Links-rechts-Paare je Körperteil. Im Profil verdeckt der Körper die
# abgewandte Seite – ein Paar zählt als sichtbar, wenn eine der beiden Seiten sichtbar ist.
KEY_PAIRS: dict[str, tuple[tuple[int, int], ...]] = {
    "feet": ((LEFT_ANKLE, RIGHT_ANKLE),),
    "hands": ((LEFT_WRIST, RIGHT_WRIST),),
    "torso": ((LEFT_SHOULDER, RIGHT_SHOULDER), (LEFT_HIP, RIGHT_HIP)),
}

# Punktpaare (vorne, hinten) für die Blickrichtung im Profil: Nase vor den Ohren, Zehen vor
# der Ferse (siehe normalization.facing_score).
FACING_PAIRS: tuple[tuple[int, int], ...] = (
    (NOSE, LEFT_EAR),
    (NOSE, RIGHT_EAR),
    (LEFT_FOOT, LEFT_HEEL),
    (RIGHT_FOOT, RIGHT_HEEL),
)

# Links-rechts-Paare (für Spiegel-Augmentation in Teil 2)
LEFT_RIGHT_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 4),
    (2, 5),
    (3, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
    (17, 18),
    (19, 20),
    (21, 22),
    (23, 24),
    (25, 26),
    (27, 28),
    (29, 30),
    (31, 32),
)


def _mirror_permutation() -> np.ndarray:
    perm = np.arange(NUM_LANDMARKS)
    for a, b in LEFT_RIGHT_PAIRS:
        perm[a], perm[b] = b, a
    return perm


MIRROR_PERM: np.ndarray = _mirror_permutation()

# Skelettkanten zum Zeichnen (Körper; Kopf nur Ohr–Nase–Ohr)
EDGES: tuple[tuple[int, int], ...] = (
    (LEFT_EAR, NOSE),
    (NOSE, RIGHT_EAR),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_WRIST, 17),
    (LEFT_WRIST, 19),
    (LEFT_WRIST, 21),
    (17, 19),
    (RIGHT_WRIST, 18),
    (RIGHT_WRIST, 20),
    (RIGHT_WRIST, 22),
    (18, 20),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),
    (LEFT_ANKLE, LEFT_HEEL),
    (LEFT_HEEL, LEFT_FOOT),
    (LEFT_ANKLE, LEFT_FOOT),
    (RIGHT_ANKLE, RIGHT_HEEL),
    (RIGHT_HEEL, RIGHT_FOOT),
    (RIGHT_ANKLE, RIGHT_FOOT),
)


def is_left(index: int) -> bool:
    """``True`` für Landmarks der linken Körperseite (anatomisch, z. B. auch ``mouth_left``)."""
    name = NAMES[index]
    return name.startswith("left_") or name.endswith("_left")


def is_right(index: int) -> bool:
    """``True`` für Landmarks der rechten Körperseite (anatomisch, z. B. auch ``mouth_right``)."""
    name = NAMES[index]
    return name.startswith("right_") or name.endswith("_right")


def _mean_of(lm: np.ndarray, a: int, b: int) -> np.ndarray:
    return 0.5 * (lm[..., a, :2] + lm[..., b, :2])


def hip_mid(lm: np.ndarray) -> np.ndarray:
    """Hüftmitte (x, y) – Ursprung der Normalisierung. Form ``[..., 2]``."""
    return _mean_of(lm, LEFT_HIP, RIGHT_HIP)


def shoulder_mid(lm: np.ndarray) -> np.ndarray:
    """Schultermitte (x, y). Form ``[..., 2]``."""
    return _mean_of(lm, LEFT_SHOULDER, RIGHT_SHOULDER)


def pair_visibility(lm: np.ndarray, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """Visibility der jeweils besser sichtbaren Seite ``[..., P]`` (NaN zählt als 0)."""
    vis = np.nan_to_num(np.asarray(lm)[..., VIS], nan=0.0)
    return np.stack([np.maximum(vis[..., a], vis[..., b]) for a, b in pairs], axis=-1)


def head_center(
    lm: np.ndarray, points: Sequence[int] = HEAD, min_visibility: float = 0.0
) -> np.ndarray:
    """Kopfmitte als nach Visibility gewichtetes Mittel der Ohren. Form ``[..., 2]``.

    Die Gewichtung zieht den Punkt zum sichtbaren Ohr, wenn das abgewandte Ohr verdeckt ist
    (Profil). Ohne Visibility-Spalte (``C < 4``) wird ungewichtet gemittelt.
    Sind alle Punkte unsichtbar oder NaN, ist das Ergebnis NaN.
    """
    idx = list(points)
    xy = lm[..., idx, :2]
    if lm.shape[-1] > VIS:
        w = np.nan_to_num(lm[..., idx, VIS].astype(np.float64), nan=0.0)
        w = np.where(w >= min_visibility, w, 0.0)
    else:
        w = np.ones(xy.shape[:-1])
    w = np.where(np.isnan(xy).any(axis=-1), 0.0, w)
    wsum = w.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        center = (np.nan_to_num(xy) * w[..., None]).sum(axis=-2) / wsum
    return np.where(wsum > 0, center, np.nan)


def mirror_landmarks(lm: np.ndarray, normalized: bool = True) -> np.ndarray:
    """Spiegelt Landmarks horizontal: Links-rechts-Paare tauschen und x spiegeln.

    ``normalized=True``: Bildkoordinaten in [0, 1] → ``x' = 1 - x``;
    sonst zentrierte Koordinaten → ``x' = -x``. Zweimal spiegeln ergibt die Identität.
    """
    out = lm[..., MIRROR_PERM, :].copy()
    out[..., X] = 1.0 - out[..., X] if normalized else -out[..., X]
    return out
