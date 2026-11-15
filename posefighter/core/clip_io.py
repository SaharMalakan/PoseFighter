"""Clips speichern/laden: NPZ mit Skelettdaten + JSON-Metadaten (``schema_version = 1``).

Rohdaten sind **unveränderlich**: Review-Ergebnisse landen in ``data/annotations.csv``.
Es werden nur Skelettkoordinaten gespeichert, keine Bilder. Format: ``docs/datenformat.md``.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from posefighter.core.landmarks import KEY_PAIRS, pair_visibility
from posefighter.paths import PROJECT_ROOT

SCHEMA_VERSION = 1


@dataclass
class Clip:
    """Ein aufgenommener Clip (eine Aktion oder eine lange Sequenz)."""

    lm_img: np.ndarray  # float32[T, 33, 5]: x, y, z, visibility, presence (ungespiegelt)
    lm_world: np.ndarray  # float32[T, 33, 3]
    t_ms: np.ndarray  # float64[T] relativ zum Clipstart
    valid: np.ndarray  # bool[T]
    meta: dict[str, Any]

    def __len__(self) -> int:
        return len(self.t_ms)


# ------------------------------------------------------------------------------------------
# Namen und Pfade
# ------------------------------------------------------------------------------------------


def make_session_id(protocol_name: str, now: datetime | None = None) -> str:
    """``YYYYMMDD-HHMMSS_<protocol>``."""
    return f"{(now or datetime.now()):%Y%m%d-%H%M%S}_{protocol_name}"


def make_clip_id(
    participant: str, session_id: str, idx: int, label: str, variant: str | None = None
) -> str:
    """``<participant>_<session_id>_<idx:04d>_<label>[_<variant>]``."""
    base = f"{participant}_{session_id}_{idx:04d}_{label}"
    return f"{base}_{variant}" if variant else base


def clip_path(out_dir: Path, participant: str, session_id: str, clip_id: str) -> Path:
    """``<out_dir>/<participant>/<session_id>/<clip_id>.npz``."""
    return Path(out_dir) / participant / session_id / f"{clip_id}.npz"


# ------------------------------------------------------------------------------------------
# Speichern / Laden
# ------------------------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"nicht JSON-serialisierbar: {type(obj).__name__}")


def save_clip(path: Path, clip: Clip) -> None:
    """Schreibt atomar (temporäre Datei + Umbenennen): Abbruch hinterlässt keine halben Clips."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**clip.meta, "schema_version": SCHEMA_VERSION}
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            lm_img=np.asarray(clip.lm_img, np.float32).reshape(-1, 33, 5),
            lm_world=np.asarray(clip.lm_world, np.float32).reshape(-1, 33, 3),
            t_ms=np.asarray(clip.t_ms, np.float64),
            valid=np.asarray(clip.valid, bool),
            meta=np.array(json.dumps(meta, ensure_ascii=False, default=_json_default)),
        )
    os.replace(tmp, path)


def _check_schema(meta: dict[str, Any], path: Path) -> None:
    version = meta.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"{path.name}: schema_version {version!r}, erwartet {SCHEMA_VERSION}")


def load_meta(path: Path) -> dict[str, Any]:
    """Nur die Metadaten (schnell, lädt die Arrays nicht)."""
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta"]))
    _check_schema(meta, Path(path))
    return meta


def load_clip(path: Path) -> Clip:
    """Lädt einen Clip (``allow_pickle=False``) und prüft die Schema-Version."""
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta"]))
        _check_schema(meta, Path(path))
        return Clip(
            lm_img=npz["lm_img"],
            lm_world=npz["lm_world"],
            t_ms=npz["t_ms"],
            valid=npz["valid"],
            meta=meta,
        )


def n_frames(path: Path) -> int:
    with np.load(path, allow_pickle=False) as npz:
        return int(npz["t_ms"].shape[0])


# ------------------------------------------------------------------------------------------
# Qualität
# ------------------------------------------------------------------------------------------


def quality(clip: Clip, min_visibility: float = 0.5) -> dict[str, float]:
    """``valid_ratio``, ``mean_key_visibility`` (über gültige Frames), ``max_gap_ms`` und
    die mittlere Visibility der Füße/Hände/Rumpf (für eine verständliche Ablehnungsbegründung).

    Je Links-rechts-Paar zählt die besser sichtbare Seite (``KEY_PAIRS``) – im Profil ist die
    abgewandte Seite verdeckt."""
    valid = np.asarray(clip.valid, bool)
    lm = np.asarray(clip.lm_img)[valid]
    t = np.asarray(clip.t_ms, np.float64)

    def mean_vis(pairs) -> float:
        return float(pair_visibility(lm, pairs).mean()) if valid.any() else 0.0

    gaps = np.diff(t) if len(t) > 1 else np.array([0.0])
    return {
        "valid_ratio": float(valid.mean()) if len(valid) else 0.0,
        "mean_key_visibility": mean_vis([p for pairs in KEY_PAIRS.values() for p in pairs]),
        "max_gap_ms": float(gaps.max()) if len(gaps) else 0.0,
        **{f"{part}_visibility": mean_vis(pairs) for part, pairs in KEY_PAIRS.items()},
    }


def check_quality(
    q: dict[str, float],
    min_valid_ratio: float = 0.9,
    min_key_visibility: float = 0.5,
    max_gap_ms: float = 200.0,
) -> tuple[bool, str]:
    """``(ok, Grund)`` – der Grund ist für Probanden formuliert (HUD: „Wiederholen: …“).

    Neben dem Mittel über alle Schlüsselpaare muss jede Gruppe (Füße, Hände, Rumpf) im Mittel
    sichtbar sein – sonst verdeckt der Mittelwert z. B. abgeschnittene Füße (3 × 0,95 und
    1 × 0,1 ergeben 0,74).
    """
    if q["valid_ratio"] < min_valid_ratio:
        return False, f"Person zu oft nicht erkannt ({100 * q['valid_ratio']:.0f} %)"
    if q.get("feet_visibility", 1.0) < min_key_visibility:
        return False, "Füße nicht im Bild"
    if q.get("hands_visibility", 1.0) < min_key_visibility:
        return False, "Hände nicht gut sichtbar"
    if (
        q.get("torso_visibility", 1.0) < min_key_visibility
        or q["mean_key_visibility"] < min_key_visibility
    ):
        return False, "Körper nicht vollständig sichtbar"
    if q["max_gap_ms"] > max_gap_ms:
        return False, f"Bildaussetzer ({q['max_gap_ms']:.0f} ms)"
    return True, ""


# ------------------------------------------------------------------------------------------
# Herkunft (Reproduzierbarkeit)
# ------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def git_commit() -> str:
    """Kurzer Commit-Hash des Projekts (+ ``-dirty`` bei uncommitteten Änderungen)."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def provenance() -> dict[str, str]:
    """Versionen für Clip-/Session-Metadaten."""
    try:
        import mediapipe

        mp_version = mediapipe.__version__
    except ImportError:  # pragma: no cover
        mp_version = "unknown"
    return {
        "git_commit": git_commit(),
        "mediapipe_version": mp_version,
        "python_version": platform.python_version(),
    }
