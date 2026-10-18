"""Auswahl und Tracking der spielenden Person, wenn MediaPipe mehrere Posen liefert.

Start: Person nahe der Spielflächenmitte mit dem größten Rumpf. Danach: Tracking über die
nächstgelegene Hüftmitte zum Vorframe (in Rumpflängen). Nach ``max_lost_frames`` Bildern
ohne passende Pose gilt die Person als verloren und die Startauswahl greift erneut.
Zuschauer im Hintergrund (kleiner Rumpf, am Rand) werden so aussortiert.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from posefighter.core.landmarks import hip_mid, shoulder_mid


@dataclass
class PersonSelectorConfig:
    """Abschnitt ``person`` in config.yml."""

    strategy: str = "center_largest"
    center_x: float = 0.5  # Spielflächenmitte im ungespiegelten Bild (normiert)
    max_lost_frames: int = 10
    max_jump: float = 0.6  # max. Hüftversatz pro Bild in Rumpflängen
    center_weight: float = 0.5  # Gewicht des Abstands zur Mitte gegenüber der Rumpfgröße

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> PersonSelectorConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known and v is not None})


def body_geometry(poses: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """Hüftmitte (aspektkorrigiert, in Bildhöhen) und Rumpflänge pro Pose.

    ``poses``: ``[N, 33, C]`` normierte Bildkoordinaten; ``aspect`` = W/H.
    Rückgabe: ``hips [N, 2]``, ``torso [N]``.
    """
    scale = np.array([aspect, 1.0])
    hips = hip_mid(poses) * scale
    torso = np.linalg.norm(shoulder_mid(poses) * scale - hips, axis=-1)
    return hips, torso


class PersonSelector:
    """Wählt aus mehreren erkannten Posen die spielende Person und verfolgt sie."""

    def __init__(self, cfg: PersonSelectorConfig | None = None) -> None:
        self.cfg = cfg or PersonSelectorConfig()
        self._hip: np.ndarray | None = None
        self._torso: float = 0.0
        self._lost = 0

    @property
    def tracking(self) -> bool:
        return self._hip is not None

    def reset(self) -> None:
        self._hip = None
        self._torso = 0.0
        self._lost = 0

    def select(self, poses: np.ndarray, aspect: float) -> int | None:
        """Index der spielenden Person in ``poses`` oder ``None``."""
        n = 0 if poses is None else len(poses)
        if n == 0:
            self._mark_lost()
            return None
        hips, torso = body_geometry(poses, aspect)
        valid = np.isfinite(hips).all(axis=1) & np.isfinite(torso) & (torso > 1e-6)
        if not valid.any():
            self._mark_lost()
            return None

        if self._hip is not None:
            dist = np.linalg.norm(hips - self._hip, axis=1) / max(self._torso, 1e-6)
            dist[~valid] = np.inf
            best = int(np.argmin(dist))
            if dist[best] <= self.cfg.max_jump:
                self._accept(hips[best], torso[best])
                return best
            self._mark_lost()
            if self._hip is not None:  # noch im Toleranzfenster: lieber keine als die falsche
                return None

        # Startauswahl: großer Rumpf, nahe der Spielflächenmitte
        center_dist = np.abs(hips[:, 0] - self.cfg.center_x * aspect)
        score = torso - self.cfg.center_weight * center_dist
        score[~valid] = -np.inf
        best = int(np.argmax(score))
        self._accept(hips[best], torso[best])
        return best

    def _accept(self, hip: np.ndarray, torso: float) -> None:
        self._hip = hip.copy()
        self._torso = float(torso)
        self._lost = 0

    def _mark_lost(self) -> None:
        self._lost += 1
        if self._lost > self.cfg.max_lost_frames:
            self._hip = None
            self._torso = 0.0
