"""Eingabe des Aktionsnetzes: Merkmalsvektor pro Frame und Zeitfenster (Teil 2 und Teil 3).

Training (:mod:`posefighter.train`) und die spätere Live-Erkennung nutzen dieselben
Funktionen: :func:`frame_features` auf den Ausgaben von ``normalize_sequence`` (offline, ``[T]``)
bzw. ``FeatureExtractor.features`` (live, ein Frame), dann :func:`make_window` am aktuellen
Zeitpunkt. Das Fenster wird über die Capture-Zeitstempel auf feste Zeitpunkte interpoliert –
das Netz sieht dasselbe, egal ob die Kamera 16 oder 30 FPS liefert.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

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
    n_vel: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Die letzten ``window_s`` vor ``t_end`` per ``np.interp`` auf ``n_points`` Zeitpunkte.

    ``t_ms [T]`` (aufsteigend), ``feats [T, F]``. ``t_end`` als Zahl ergibt
    ``(float32[n_points, F], bool[n_points])``, als Array ``[N]`` entsprechend ``[N, …]``
    (offline ein Fenster an jedem Frame). Die Maske ist ``False`` vor dem ersten Frame und
    überall, wo ein Merkmal NaN ist (ungültige Frames, Lücken); dort steht 0.

    ``n_vel > 0``: zusätzlich die Geschwindigkeit der ersten ``n_vel`` Merkmale (die Gelenke)
    als kausale Differenz zur vorigen Stützstelle pro Sekunde → ``F + n_vel`` Spalten; gültig
    nur, wenn beide Stützstellen gültig sind. Live und offline dieselbe Funktion.
    """
    t = np.asarray(t_ms, np.float64)
    x = np.asarray(feats, np.float64)
    offs = np.linspace(-1000.0 * window_s, 0.0, n_points)
    step = offs[1] - offs[0] if n_points > 1 else 1000.0 * window_s
    if n_vel:
        offs = np.r_[offs[0] - step, offs]  # eine Stützstelle davor für die erste Differenz
    tq = np.asarray(t_end, np.float64)[..., None] + offs
    out = np.stack([np.interp(tq, t, x[:, f]) for f in range(x.shape[1])], axis=-1)
    mask = np.isfinite(out).all(axis=-1) & (tq >= t[0] - 1e-6) & (tq <= t[-1] + 1e-6)
    if n_vel:
        vel = np.diff(out[..., :n_vel], axis=-2) / (step / 1000.0)
        out = np.concatenate([out[..., 1:, :], vel], axis=-1)
        mask = mask[..., 1:] & mask[..., :-1]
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


class ActionNet(nn.Module):
    """Kleines kausales 1D-CNN: 3 Conv-Schichten (64 Kanäle, Kernel 3, links aufgefüllt), dann
    linear auf den letzten Zeitschritt (= aktueller Frame)."""

    def __init__(
        self,
        n_in: int,
        n_classes: int,
        channels: int = 64,
        kernel: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c = n_in
        for d in dilations:
            layers += [
                nn.ConstantPad1d(((kernel - 1) * d, 0), 0.0),
                nn.Conv1d(c, channels, kernel, dilation=d),
                nn.ReLU(),
            ]
            c = channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, P] → [B, K]
        return self.head(self.body(x)[:, :, -1])


class ActionClassifier:
    """Live-Erkennung (Teil 3): Merkmale je Frame puffern, Fenster wie im Training
    (:func:`make_window` auf den standardisierten Merkmalen + Maskenkanal), Netz, Softmax.
    Modell aus ``model.json`` + ``model.pt`` (:mod:`posefighter.train`)."""

    def __init__(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        self.classes: list[str] = list(meta["classes"])
        win = meta["window"]
        self.window_s = float(win["window_s"])
        self.n_points = int(win["n_points"])
        self.n_vel = int(win.get("n_vel", 0))
        self.mean = np.asarray(meta["mean"], np.float32)
        self.std = np.asarray(meta["std"], np.float32)
        m = meta["model"]
        self.net = ActionNet(
            len(self.mean) + self.n_vel + 1,
            len(self.classes),
            m["channels"],
            m["kernel"],
            tuple(m["dilations"]),
        )
        state = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()
        self._t: deque[float] = deque()
        self._f: deque[np.ndarray] = deque()

    def reset(self) -> None:
        self._t.clear()
        self._f.clear()

    def update(
        self, t_ms: float, feats: Mapping[str, Any], head_baseline: float = 0.0
    ) -> dict[str, Any]:
        """Ein Frame (``FeatureExtractor.features``) → Klasse und Wahrscheinlichkeiten."""
        self._t.append(float(t_ms))
        self._f.append(frame_features(feats, head_baseline))
        keep_ms = 1000.0 * self.window_s * (1 + 1 / max(self.n_points - 1, 1)) + 200.0
        while self._t and self._t[0] < t_ms - keep_ms:
            self._t.popleft()
            self._f.popleft()
        f = (np.stack(self._f) - self.mean) / self.std
        w, m = make_window(
            np.fromiter(self._t, np.float64), f, float(t_ms), self.window_s, self.n_points,
            self.n_vel,
        )  # fmt: skip
        x = np.concatenate([w, m[:, None].astype(np.float32)], axis=-1).T[None]
        with torch.no_grad():
            p = torch.softmax(self.net(torch.from_numpy(np.ascontiguousarray(x))), 1)[0].numpy()
        i = int(p.argmax())
        return {
            "label": self.classes[i],
            "prob": float(p[i]),
            "probs": {c: float(v) for c, v in zip(self.classes, p, strict=True)},
            "valid_ratio": float(m.mean()),
        }
