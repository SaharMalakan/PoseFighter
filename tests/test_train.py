"""Training: Labels pro Frame, Split nach Personen/Sessions, Modellgröße."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from synthetic_clips import make_clip

from posefighter.core.action import WINDOW_POINTS, feature_names
from posefighter.core.annotations import Annotation
from posefighter.core.segmentation import SegmentationConfig
from posefighter.train import (
    IGNORE,
    ActionNet,
    Sample,
    TrainConfig,
    clip_labels,
    folds,
    n_params,
    val_split,
)

CLASSES = ["idle", "lean", "jump", "crouch", "punch", "kick", "block"]


def _samples(persons: list[str], sessions: int = 2, clips: int = 5) -> list[Sample]:
    out = []
    for p in persons:
        for s in range(sessions):
            for c in range(clips):
                y = np.array([0, 0, 1 + c % 3, 0])
                out.append(Sample(f"{p}_{s}_{c}", p, f"{p}_s{s}", [], y))
    return out


def test_folds_by_person_or_session() -> None:
    for persons in (["S01", "S02", "S03"], ["P01", "P02"]):
        samples = _samples(persons)
        fs = folds(samples)
        assert [d for d, _, _ in fs] == [f"Testperson {p}" for p in persons]
        for _, rest, test in fs:
            assert len({s.participant for s in test}) == 1
            assert not {s.participant for s in test} & {s.participant for s in rest}
            assert len(rest) + len(test) == len(samples)
    # eine Person, zwei Sessions: Cross-Session in beide Richtungen
    fs = folds(_samples(["P00"], sessions=2))
    assert [d for d, _, _ in fs] == ["Testsession P00_s0", "Testsession P00_s1"]
    for _, rest, test in fs:
        assert not {s.session_id for s in test} & {s.session_id for s in rest}


def test_val_split_disjoint() -> None:
    samples = _samples(["P00"], sessions=2)
    tr, va = val_split(samples, TrainConfig())
    assert va and not {s.clip_id for s in tr} & {s.clip_id for s in va}
    assert len(tr) + len(va) == len(samples)


def test_peak_labels_are_short_and_centered_on_peak() -> None:
    from posefighter.core.normalization import FeatureConfig
    from posefighter.train import GREY_S, class_signal, clip_features

    clip = make_clip("punch")
    f = clip_features(clip.lm_img, clip.t_ms, clip.meta, FeatureConfig())
    stats: dict = {}
    y = clip_labels(clip, {}, SegmentationConfig(), CLASSES, f, stats=stats)
    punch = CLASSES.index("punch")
    core = np.flatnonzero(y == punch)
    t = clip.t_ms
    peak = int(np.nanargmax(class_signal("punch", f, feature_names())))
    assert core[0] <= peak <= core[-1]
    assert (t[core[-1]] - t[core[0]]) / 1000 == pytest.approx(0.40, abs=0.07)  # −0,3 … +0,1 s
    grey = np.flatnonzero(y == IGNORE)
    assert grey.size and (t[core[0]] - t[grey[0]]) / 1000 <= GREY_S + 0.04
    assert (y[: grey[0]] == 0).all() and y[-1] == 0  # Rest idle
    assert len(stats["durations"]["punch"]) == 1
    # ohne Höhepunkt (Schwelle unerreichbar) → Clip ignoriert und gezählt
    from posefighter import train

    old = train.MIN_PEAK["punch"]
    train.MIN_PEAK["punch"] = 99.0
    try:
        assert clip_labels(clip, {}, SegmentationConfig(), CLASSES, f, stats=stats) is None
    finally:
        train.MIN_PEAK["punch"] = old
    assert stats["no_peak"] == 1


def test_augmentation_keeps_shapes_and_changes_values() -> None:
    from posefighter.core.normalization import FeatureConfig
    from posefighter.train import clip_features, norm_stats, windows

    clip = make_clip("punch")
    f = clip_features(clip.lm_img, clip.t_ms, clip.meta, FeatureConfig())
    y = clip_labels(clip, {}, SegmentationConfig(), CLASSES, f)
    s = Sample("c", "P", "S", [(clip.t_ms, f), (clip.t_ms, f)], y)
    mean, std = norm_stats([s])
    cfg = TrainConfig()
    x0, y0 = windows([s], mean, std, cfg)
    x1, y1 = windows([s], mean, std, cfg, np.random.default_rng(1))
    n_in = len(feature_names()) + (len(feature_names()) - 5) + 1  # + Geschwindigkeit + Maske
    assert x0.shape == (len(y0), n_in, WINDOW_POINTS) and len(y1) == cfg.copies * len(y0)
    assert np.abs(x1[: len(y0)] - x0).max() > 0.1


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
    n_in = 2 * len(feature_names()) - 5 + 1  # + Geschwindigkeit der Gelenke + Maske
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


def test_camera_left_and_right_give_same_features():
    """Kamera rechts (Synthetik: Blick nach +x) und dieselbe Bewegung von links gefilmt (Bild
    horizontal gespiegelt, Gelenknamen bleiben – die Kamera sieht nur die andere Körperseite)."""
    from posefighter.core.normalization import FeatureConfig
    from posefighter.train import clip_features

    clip = make_clip("punch")
    right = np.asarray(clip.lm_img, np.float64)
    left = right.copy()
    left[..., 0] = 1.0 - left[..., 0]
    fcfg = FeatureConfig()
    f_right = clip_features(right, clip.t_ms, {**clip.meta, "camera_side": "right"}, fcfg)
    f_left = clip_features(left, clip.t_ms, {**clip.meta, "camera_side": "left"}, fcfg)
    np.testing.assert_allclose(f_left, f_right, atol=1e-5)
    # falsche Seite → vorne/hinten vertauscht (deshalb die Warnung im HUD)
    f_wrong = clip_features(left, clip.t_ms, {**clip.meta, "camera_side": "right"}, fcfg)
    assert np.abs(f_wrong - f_right).max() > 0.1


def test_fixed_facing_and_mismatch_warning():
    from posefighter.core.normalization import FeatureConfig, FeatureExtractor, camera_facing
    from posefighter.core.synthetic import standing_pose

    assert camera_facing("left") == -1 and camera_facing("right") == 1
    assert camera_facing(None) is None
    lm = standing_pose(yaw_deg=180)  # Nase zeigt im Bild nach links = Kamera links
    for side, warn in (("left", False), ("right", True)):
        ex = FeatureExtractor(FeatureConfig(fixed_facing=camera_facing(side)))
        for i in range(45):  # 1,5 s
            m = ex.measure(lm, True, int(i * 1e9 / 30), [1280, 720])
            f = ex.features(lm, m, i, [1280, 720])
        assert f["facing"] == camera_facing(side) and f["facing_mismatch"] is warn
