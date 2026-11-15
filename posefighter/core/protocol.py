"""Aufnahmeprotokolle (YAML) → deterministischer Aufnahmeplan.

Drei Modi:
- ``clips``: Einzelclips je Klasse/Variante mit Wiederholungen, gemischt mit Seed.
- ``sequence``: eine lange Aufnahme mit zufälligen Cues (Streaming-Evaluation in Teil 2).
- ``free``: eine lange Aufnahme mit wechselnden Alltagsanweisungen (Negativdaten, alles ``idle``).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from posefighter.paths import resolve_path

MODES = ("clips", "sequence", "free")
_DIR_VARIANT = re.compile(r"^(forward|back)_(\w+)$")


@dataclass
class ClipSpec:
    """Ein geplanter Einzelclip."""

    idx: int  # Position im Plan (0-basiert, nach dem Mischen)
    label: str
    variant: str | None
    rep: int  # Wiederholung innerhalb (Label, Variante), ab 1
    pre_roll_s: float
    duration_s: float
    instruction: str
    extra: dict[str, str] = field(default_factory=dict)  # z. B. lean_dir/lean_type
    retry: int = 0  # wie oft schon wiederholt (nach automatischer Ablehnung)


@dataclass
class Cue:
    """Ein Cue im Sequenz-Modus (Zeit relativ zum Aufnahmestart)."""

    t_s: float
    label: str
    variant: str | None


@dataclass
class Prompt:
    """Eine Alltagsanweisung im Frei-Modus (Zeit relativ zum Aufnahmestart)."""

    t_s: float
    text: str


@dataclass
class Protocol:
    """Geladenes Protokoll; ``raw`` enthält den YAML-Inhalt unverändert (für session.json)."""

    name: str
    mode: str
    raw: dict[str, Any]
    path: str = ""

    @classmethod
    def load(cls, path: str | Path) -> Protocol:
        p = resolve_path(path)
        with p.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        mode = raw.get("mode", "clips")
        if mode not in MODES:
            raise ValueError(f"{p.name}: mode muss einer von {MODES} sein, nicht {mode!r}")
        return cls(name=str(raw.get("name", p.stem)), mode=mode, raw=raw, path=str(path))

    def get(self, key: str, default: Any = None) -> Any:
        value = self.raw.get(key, default)
        return default if value is None else value

    def validate(self, labels: list[str]) -> None:
        """Alle verwendeten Klassen müssen in ``config.labels`` stehen."""
        used = set(self.raw.get("classes", {}) or {}) | set(self.raw.get("cue_classes", []) or [])
        if self.mode == "free":
            used.add(self.get("label", "idle"))
        unknown = sorted(used - set(labels))
        if unknown:
            raise ValueError(f"Protokoll {self.name}: unbekannte Labels {unknown} (config.labels)")


def variant_extra(label: str, variant: str | None) -> dict[str, str]:
    """Zusatzfelder aus Varianten der Form ``<richtung>_<typ>``, z. B. lean ``forward_tap`` →
    ``{"lean_dir": "forward", "lean_type": "tap"}``."""
    m = _DIR_VARIANT.match(variant or "")
    if not m:
        return {}
    return {f"{label}_dir": m.group(1), f"{label}_type": m.group(2)}


def instruction_for(spec: dict[str, Any], variant: str | None) -> str:
    """Anweisung je Variante: ``instructions[variante]``/``[suffix]``, sonst ``instruction``."""
    by_variant = spec.get("instructions") or {}
    if variant:
        if variant in by_variant:
            return str(by_variant[variant])
        suffix = variant.rsplit("_", 1)[-1]
        if suffix in by_variant:
            return str(by_variant[suffix])
    return str(spec.get("instruction", ""))


def build_plan(protocol: Protocol, reps_override: int | None = None) -> list[ClipSpec]:
    """Clip-Plan: Varianten gleichmäßig verteilt, gemischt mit ``seed`` (deterministisch)."""
    if protocol.mode != "clips":
        raise ValueError("build_plan nur für mode: clips")
    defaults = protocol.get("defaults", {})
    plan: list[ClipSpec] = []
    for label, spec in (protocol.raw.get("classes") or {}).items():
        spec = spec or {}
        reps = int(spec.get("reps", 0))
        if reps <= 0:
            continue
        if reps_override is not None:
            reps = int(reps_override)
        variants = list(spec.get("variants") or [None])
        for vi, variant in enumerate(variants):
            count = reps // len(variants) + (1 if vi < reps % len(variants) else 0)
            for rep in range(1, count + 1):
                plan.append(
                    ClipSpec(
                        idx=-1,
                        label=label,
                        variant=variant,
                        rep=rep,
                        pre_roll_s=float(spec.get("pre_roll_s", defaults.get("pre_roll_s", 1.0))),
                        duration_s=float(spec.get("duration_s", defaults.get("duration_s", 2.5))),
                        instruction=instruction_for(spec, variant),
                        extra=variant_extra(label, variant),
                    )
                )
    if protocol.get("shuffle", True):
        random.Random(protocol.get("seed", 0)).shuffle(plan)
    for i, clip in enumerate(plan):
        clip.idx = i
    return plan


def build_cues(protocol: Protocol) -> list[Cue]:
    """Cue-Liste für ``mode: sequence`` (Zeiten in s ab Aufnahmestart)."""
    if protocol.mode != "sequence":
        raise ValueError("build_cues nur für mode: sequence")
    rng = random.Random(protocol.get("seed", 0))
    duration = float(protocol.get("duration_s", 90))
    lo, hi = (float(v) for v in protocol.get("cue_interval_s", [1.5, 3.5]))
    classes = list(protocol.get("cue_classes", []))
    variants = protocol.get("cue_variants", {}) or {}
    lead_in = float(protocol.get("lead_in_s", 2.0))  # Ruhe am Anfang (Baseline)
    tail = float(protocol.get("tail_s", 2.0))  # letzte Aktion soll fertig werden
    hold_gap = float(protocol.get("hold_min_gap_s", 2.5))  # nach „halten“-Cues mehr Abstand
    cues: list[Cue] = []
    t = lead_in
    while classes and t < duration - tail:
        label = rng.choice(classes)
        options = variants.get(label) or [None]
        variant = rng.choice(options)
        cues.append(Cue(round(t, 3), label, variant))
        gap = rng.uniform(lo, hi)
        if variant and variant.endswith("_hold"):
            gap = max(gap, hold_gap)
        t += gap
    return cues


def build_prompts(protocol: Protocol) -> list[Prompt]:
    """Anweisungen für ``mode: free`` – gemischt, im Abstand ``prompt_every_s``."""
    if protocol.mode != "free":
        raise ValueError("build_prompts nur für mode: free")
    prompts = list(protocol.get("prompts", []))
    if not prompts:
        return []
    rng = random.Random(protocol.get("seed", 0))
    duration = float(protocol.get("duration_s", 60))
    every = float(protocol.get("prompt_every_s", 8))
    order: list[str] = []
    out: list[Prompt] = []
    t = 0.0
    while t < duration:
        if not order:
            order = prompts[:]
            rng.shuffle(order)
        out.append(Prompt(round(t, 3), order.pop()))
        t += every
    return out
