import itertools
from collections import Counter

import pytest
import yaml

from posefighter.core.protocol import (
    Protocol,
    build_cues,
    build_plan,
    build_prompts,
    instruction_for,
    variant_extra,
)

LABELS = ["idle", "lean", "jump", "crouch", "punch", "kick", "block", "special"]


def test_basis_plan_length_and_variants():
    proto = Protocol.load("protocols/basis.yml")
    proto.validate(LABELS)
    plan = build_plan(proto)
    assert len(plan) == 16 + 16 + 10 + 10 + 10 + 16 + 8 + 16  # + special (Projektil)
    counts = Counter((c.label, c.variant) for c in plan)
    assert counts[("punch", "left")] == counts[("punch", "right")] == 8
    # Projektil: je 8 mit Brust und mit Rücken zur Kamera, eigene Anweisung je Variante
    assert counts[("special", "zur_kamera")] == counts[("special", "weg_von_kamera")] == 8
    special = {c.variant: c for c in plan if c.label == "special"}
    assert "Brust" in special["zur_kamera"].instruction
    assert "Rücken" in special["weg_von_kamera"].instruction
    assert special["zur_kamera"].duration_s == 3.5 and special["zur_kamera"].extra == {}
    lean_variants = ("forward_tap", "back_tap", "forward_hold", "back_hold")
    assert {counts[("lean", v)] for v in lean_variants} == {4}
    assert [c.idx for c in plan] == list(range(len(plan)))


def test_same_seed_same_plan_other_seed_differs():
    proto = Protocol.load("protocols/basis.yml")
    a = [(c.label, c.variant) for c in build_plan(proto)]
    b = [(c.label, c.variant) for c in build_plan(proto)]
    assert a == b
    proto.raw["seed"] = 43
    assert [(c.label, c.variant) for c in build_plan(proto)] != a


def test_durations_instructions_and_lean_extra():
    plan = build_plan(Protocol.load("protocols/basis.yml"))
    kick = next(c for c in plan if c.label == "kick")
    punch = next(c for c in plan if c.label == "punch")
    assert (kick.duration_s, kick.pre_roll_s, punch.duration_s) == (3.0, 1.0, 2.5)
    hold = next(c for c in plan if c.variant == "back_hold")
    tap = next(c for c in plan if c.variant == "forward_tap")
    assert hold.extra == {"lean_dir": "back", "lean_type": "hold"}
    assert "halten" in hold.instruction and "sofort zurück" in tap.instruction
    assert punch.extra == {}


def test_reps_override():
    plan = build_plan(Protocol.load("protocols/basis.yml"), reps_override=2)
    assert Counter(c.label for c in plan) == {
        "punch": 2, "kick": 2, "jump": 2, "crouch": 2, "block": 2, "lean": 2, "idle": 2,
        "special": 2,
    }  # fmt: skip


def test_variant_helpers():
    assert variant_extra("lean", "forward_tap") == {"lean_dir": "forward", "lean_type": "tap"}
    assert variant_extra("punch", "left") == {}
    spec = {"instruction": "allgemein", "instructions": {"tap": "kurz", "back_hold": "speziell"}}
    assert instruction_for(spec, "forward_tap") == "kurz"
    assert instruction_for(spec, "back_hold") == "speziell"
    assert instruction_for(spec, None) == "allgemein"


def test_sequence_cues_deterministic_and_spaced():
    proto = Protocol.load("protocols/sequenz.yml")
    proto.validate(LABELS)
    cues = build_cues(proto)
    assert cues == build_cues(proto)
    assert cues[0].t_s >= 2.0 and cues[-1].t_s <= 90 - 2.0
    for a, b in itertools.pairwise(cues):
        gap = b.t_s - a.t_s
        assert gap >= 1.5 - 1e-6
        if a.variant and a.variant.endswith("_hold"):
            assert gap >= 2.5 - 1e-6
    assert {c.label for c in cues} <= set(proto.raw["cue_classes"])
    assert all(c.variant in ("left", "right") for c in cues if c.label in ("punch", "kick"))


def test_free_prompts_cycle():
    proto = Protocol.load("protocols/frei.yml")
    prompts = build_prompts(proto)
    assert [p.t_s for p in prompts[:3]] == [0.0, 8.0, 16.0]
    assert len(prompts) == 8  # 0..56 s
    first_round = {p.text for p in prompts[:7]}
    assert first_round == set(proto.raw["prompts"])


def test_validate_unknown_label(tmp_path):
    path = tmp_path / "x.yml"
    path.write_text(
        yaml.safe_dump({"name": "x", "mode": "clips", "classes": {"dance": {"reps": 1}}})
    )
    with pytest.raises(ValueError, match="dance"):
        Protocol.load(path).validate(LABELS)
