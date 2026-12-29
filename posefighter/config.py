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


def set_nested(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """Setzt einen Wert in Punktnotation, z. B. ``set_nested(cfg, "camera.width", 1280)``."""
    node = cfg
    *parents, last = dotted.split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[last] = value


def profile_overrides(cfg: dict[str, Any], section: str, name: str) -> dict[str, Any]:
    """Werte eines Profils aus ``cfg[section][name]`` als flaches ``{Punktschlüssel: Wert}``."""
    profiles = cfg.get(section) or {}
    if name not in profiles:
        raise ValueError(
            f"{section}: Profil {name!r} gibt es nicht (erlaubt: {', '.join(profiles)})"
        )
    return dict(profiles[name] or {})
