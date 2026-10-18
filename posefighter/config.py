"""Konfiguration laden – ohne SignalHub, für Skripte, Tests und Offline-Werkzeuge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from posefighter.paths import PROJECT_ROOT, resolve_path

DEFAULT_CONFIG: Path = PROJECT_ROOT / "config.yml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Lädt die YAML-Konfiguration (Standard: config.yml im Projektordner)."""
    cfg_path = resolve_path(path) if path is not None else DEFAULT_CONFIG
    with cfg_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def cfg_get(cfg: dict[str, Any] | None, key: str, default: Any = None) -> Any:
    """Liest einen Wert in Punktnotation, z. B. ``cfg_get(cfg, "camera.width", 1280)``.

    Fehlende Schlüssel und ``None``-Werte ergeben ``default``.
    """
    node: Any = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return default if node is None else node
