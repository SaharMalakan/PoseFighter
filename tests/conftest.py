"""Gemeinsame Test-Hilfen: synthetische Skelette (ohne Kamera, ohne MediaPipe)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from posefighter.core import landmarks as L

# Grobe Standpose in normierten Bildkoordinaten (ungespiegelt, Bild 16:9, Person mittig).
# Anatomisch rechts = kleineres x im ungespiegelten Bild (die Person schaut zur Kamera).
_STAND = {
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


@pytest.fixture
def stand() -> np.ndarray:
    return standing_pose()


@pytest.fixture
def person_image() -> Path:
    """Beispielbild mit Person (Oberkörper) aus den matplotlib-Beispieldaten."""
    import matplotlib

    path = Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    if not path.exists():
        pytest.skip("grace_hopper.jpg nicht vorhanden")
    return path
