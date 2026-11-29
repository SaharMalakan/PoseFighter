"""Eingabe des Aktionsnetzes: Merkmalsvektor pro Frame und Zeitfenster (Teil 2 und Teil 3).

Training (:mod:`posefighter.train`) und die spätere Live-Erkennung nutzen dieselben
Funktionen: :func:`frame_features` auf den Ausgaben von ``normalize_sequence`` (offline, ``[T]``)
bzw. ``FeatureExtractor.features`` (live, ein Frame), dann :func:`make_window` am aktuellen
Zeitpunkt. Das Fenster wird über die Capture-Zeitstempel auf feste Zeitpunkte interpoliert –
das Netz sieht dasselbe, egal ob die Kamera 16 oder 30 FPS liefert.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from posefighter.core.landmarks import JOINT_SETS, NAMES

WINDOW_S = 0.5  # Länge des Fensters vor dem aktuellen Frame
WINDOW_POINTS = 16  # Stützstellen im Fenster (gleichabständig, letzte = aktueller Zeitpunkt)

SCALAR_FEATURES = ("root_vel_x", "root_vel_y", "root_height", "head_offset", "ankle_lift")


def feature_names(joints: Sequence[int] = JOINT_SETS["body"]) -> list[str]:
    """Namen der Spalten von :func:`frame_features`."""
    return [f"{NAMES[j]}_{ax}" for j in joints for ax in ("x", "y")] + list(SCALAR_FEATURES)


def frame_features(feats: Mapping[str, Any], head_baseline: float = 0.0) -> np.ndarray:
    """``float32[..., F]``: Gelenke im Körperframe, Hüftgeschwindigkeit, Hüfthöhe, Kopfversatz
    (minus Kalibrierungs-Baseline) und Knöchelhub – alles in Rumpflängen, NaN bleibt NaN."""
    joints = np.asarray(feats["joints_norm"], np.float64)
    head = np.asarray(feats["head_offset"], np.float64) - float(head_baseline or 0.0)
    parts = [
        joints.reshape(*joints.shape[:-2], -1),
        np.asarray(feats["root_vel"], np.float64),
        np.asarray(feats["root_height"], np.float64)[..., None],
        head[..., None],
        np.asarray(feats["ankle_lift"], np.float64)[..., None],
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32)


def make_window(
    t_ms: np.ndarray,
    feats: np.ndarray,
    t_end: float | np.ndarray,
    window_s: float = WINDOW_S,
    n_points: int = WINDOW_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Die letzten ``window_s`` vor ``t_end`` per ``np.interp`` auf ``n_points`` Zeitpunkte.

    ``t_ms [T]`` (aufsteigend), ``feats [T, F]``. ``t_end`` als Zahl ergibt
    ``(float32[n_points, F], bool[n_points])``, als Array ``[N]`` entsprechend ``[N, …]``
    (offline ein Fenster an jedem Frame). Die Maske ist ``False`` vor dem ersten Frame und
    überall, wo ein Merkmal NaN ist (ungültige Frames, Lücken); dort steht 0.
    """
    t = np.asarray(t_ms, np.float64)
    x = np.asarray(feats, np.float64)
    tq = np.asarray(t_end, np.float64)[..., None] + np.linspace(-1000.0 * window_s, 0.0, n_points)
    out = np.stack([np.interp(tq, t, x[:, f]) for f in range(x.shape[1])], axis=-1)
    mask = np.isfinite(out).all(axis=-1) & (tq >= t[0] - 1e-6) & (tq <= t[-1] + 1e-6)
    out = np.where(mask[..., None], out, 0.0)
    return out.astype(np.float32), mask


def resolve_action(label: str, turned: bool, push: bool = False) -> str:
    """Live-Entscheidung (Teil C): Netz-Klasse + Regel „gedreht“ + Regel-Stoß Richtung TV.

    Projektil (``special``) nur in gedrehter Haltung: dort wird auch ``punch`` (und ein per Regel
    erkannter Stoß) zum Projektil. Im Profil gibt es nie ein Projektil (``special`` → ``idle``).
    """
    if turned:
        return "special" if label in ("special", "punch") or push else label
    return "idle" if label == "special" else label
