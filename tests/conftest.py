"""Gemeinsame Test-Hilfen: synthetische Skelette (ohne Kamera, ohne MediaPipe)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from posefighter.core.synthetic import standing_pose

__all__ = ["standing_pose"]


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
