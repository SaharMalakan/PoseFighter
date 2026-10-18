"""Projektpfade: relative Pfade aus der Konfiguration gelten ab dem Projektordner."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    """Löst einen Pfad relativ zum Projektordner auf (absolute Pfade bleiben unverändert)."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
