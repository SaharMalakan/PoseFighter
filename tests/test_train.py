"""Training: Labels pro Frame, Split nach Personen/Sessions, Modellgröße."""

from __future__ import annotations

import numpy as np
import torch
from synthetic_clips import make_clip

from posefighter.core.action import WINDOW_POINTS, feature_names
from posefighter.core.annotations import Annotation
from posefighter.core.segmentation import SegmentationConfig
from posefighter.train import IGNORE, ActionNet, Sample, clip_labels, n_params, split

CLASSES = ["idle", "lean", "jump", "crouch", "punch", "kick", "block"]


def _samples(persons: list[str], sessions: int = 2, clips: int = 5) -> list[Sample]:
    out = []
    for p in persons:
        for s in range(sessions):
            for c in range(clips):
                y = np.array([0, 0, 1 + c % 3, 0])
                out.append(Sample(f"{p}_{s}_{c}", p, f"{p}_s{s}", [], y))
    return out


def test_split_separates_persons() -> None:
    for persons in (["S01", "S02", "S03"], ["P01", "P02", "P03", "P04", "P05"]):
        samples = _samples(persons)
        for test_person in [None, *persons]:  # Endmodell und jede Leave-one-person-out-Runde
            train, val, test, _ = split(samples, test_person=test_person)
            test_p = {s.participant for s in test}
            assert len(test_p) == 1
            assert not test_p & {s.participant for s in train + val}
            ids = [s.clip_id for s in train + val + test]
            assert len(ids) == len(set(ids)) == len(samples)  # jeder Clip genau einmal
        train, val, _, _ = split(samples, test_person=persons[0])
        if len(persons) >= 4:  # ≥ 3 Trainingspersonen: auch die Validierung ist eine Person
            assert not {s.participant for s in val} & {s.participant for s in train}


def test_split_by_session_below_three_persons() -> None:
    samples = _samples(["P01", "P02"], sessions=3)
    train, val, test, desc = split(samples)
    assert desc.startswith("Testsession")
    assert len({s.session_id for s in test}) == 1
    assert not {s.session_id for s in test} & {s.session_id for s in train + val}


def test_clip_labels_onset_offset_and_boundaries() -> None:
    clip = make_clip("punch")
    cfg = SegmentationConfig()
    y = clip_labels(clip, {}, cfg, CLASSES)
    punch = CLASSES.index("punch")
    on = int(np.argmax(y == IGNORE))
    assert (y[:on] == 0).all()  # vor dem Schlag idle
    assert (y[on : on + 5] == IGNORE).all()  # 2 Frames um den Onset (±2) ignoriert
    assert (y == punch).sum() > 5 and (y[-5:] == 0).all()

    # Review-Werte haben Vorrang vor der automatischen Segmentierung
    ann = Annotation(clip.meta["clip_id"], -1, "accepted", onset_frame=40, offset_frame=50)
    y = clip_labels(clip, {ann.key: ann}, cfg, CLASSES)
    assert (y[43:48] == punch).all() and (y[38:43] == IGNORE).all() and y[37] == 0
    assert (y[48:53] == IGNORE).all() and y[53] == 0

    ann.status = "rejected"
    assert clip_labels(clip, {ann.key: ann}, cfg, CLASSES) is None


def test_model_is_small_and_causal() -> None:
    n_in = len(feature_names()) + 1  # + Maske
    model = ActionNet(n_in, len(CLASSES))
    assert n_params(model) <= 50_000
    x = torch.randn(2, n_in, WINDOW_POINTS)
    out = model(x)
    assert out.shape == (2, len(CLASSES))
    # kausal: Änderungen am Ende ändern nichts an früheren Zeitschritten
    y = x.clone()
    y[:, :, -1] += 5.0
    with torch.no_grad():
        np.testing.assert_allclose(model.body(x)[:, :, :-1], model.body(y)[:, :, :-1], atol=1e-6)
