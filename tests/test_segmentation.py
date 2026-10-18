import numpy as np
import pytest
from synthetic_clips import FPS, make_clip

from posefighter.config import load_config
from posefighter.core.segmentation import (
    SegmentationConfig,
    cue_windows,
    motion_energy,
    segment,
    segment_window,
    threshold,
)

T_MS = np.arange(90) * 1000.0 / FPS


def _energy(bumps, n=90, noise=0.05, seed=0):
    e = np.abs(np.random.default_rng(seed).normal(0, noise, n))
    for a, b, h in bumps:
        e[a:b] += h
    return e


def test_onset_offset_on_synthetic_energy():
    e = _energy([(33, 48, 3.0)])
    seg = segment(e, T_MS, cue_frame=30, cfg=SegmentationConfig())
    assert 31 <= seg.onset <= 35 and 45 <= seg.offset <= 49 and 33 <= seg.peak < 48


def test_threshold_from_pre_roll():
    e = _energy([])
    thr = threshold(e, slice(0, 30), k_mad=4.0, min_threshold=0.0)
    assert 0.05 < thr < 0.5
    assert threshold(np.zeros(90), slice(0, 30), 4.0, 0.2) == 0.2  # Untergrenze


def test_merge_gap_bridges_hold_phase():
    e = _energy([(33, 40, 2.0), (52, 60, 3.0)])  # runter … (0.4 s halten) … hoch
    cfg = SegmentationConfig(merge_gap_s={"default": 0.1, "crouch": 1.0})
    short = segment(e, T_MS, 30, cfg, label="punch")
    merged = segment(e, T_MS, 30, cfg, label="crouch")
    assert short.onset == merged.onset and 32 <= merged.onset <= 35
    assert merged.offset >= 58  # beide Abschnitte zusammen
    assert 58 <= short.offset <= 60  # nur der Abschnitt mit dem Maximum


def test_no_activity_gives_none():
    assert segment(_energy([]), T_MS, 30, SegmentationConfig(min_threshold=0.5)) is None


def test_punch_clip_onset_near_action():
    clip = make_clip("punch", pre_s=1.0, act_s=0.5)
    cfg = SegmentationConfig.from_config(load_config())
    (win,) = cue_windows(clip)
    energy, seg = segment_window(clip, win, cfg)
    assert energy.shape == (len(clip),)
    t_on, t_off = clip.t_ms[seg.onset] / 1000, clip.t_ms[seg.offset] / 1000
    assert t_on == pytest.approx(1.0, abs=0.15)  # Aktion beginnt bei 1,0 s
    assert t_off == pytest.approx(1.5, abs=0.25)  # und endet bei 1,5 s


def test_lean_uses_head_energy_and_jump_root():
    cfg = SegmentationConfig.from_config(load_config())
    for action in ("lean", "jump"):
        clip = make_clip(action, pre_s=1.0, act_s=0.6)
        (win,) = cue_windows(clip)
        _, seg = segment_window(clip, win, cfg)
        assert seg is not None, action
        assert clip.t_ms[seg.onset] / 1000 == pytest.approx(1.0, abs=0.2), action


def test_idle_has_no_segment():
    clip = make_clip("stand")
    clip.meta["label"] = "idle"
    (win,) = cue_windows(clip)
    energy, seg = segment_window(clip, win, SegmentationConfig())
    assert seg is None and len(energy) == len(clip)


def test_sequence_windows_per_cue():
    clip = make_clip("punch", pre_s=1.0, act_s=0.5, post_s=2.5)
    clip.meta.update(mode="sequence", label="sequence", cues=[
        {"frame_idx": 30, "t_ms": 1000.0, "label": "punch", "variant": "right"},
        {"frame_idx": 75, "t_ms": 2500.0, "label": "punch", "variant": "left"},
    ])  # fmt: skip
    wins = cue_windows(clip)
    assert [(w.cue_index, w.start, w.end) for w in wins] == [(0, 30, 75), (1, 75, len(clip))]
    _, seg0 = segment_window(clip, wins[0], SegmentationConfig.from_config(load_config()))
    assert clip.t_ms[seg0.onset] / 1000 == pytest.approx(1.0, abs=0.15)
    _, seg1 = segment_window(clip, wins[1], SegmentationConfig.from_config(load_config()))
    assert seg1 is None  # zweiter Cue ohne Bewegung


def test_motion_energy_handles_nan():
    clip = make_clip("punch")
    lm = clip.lm_img.copy()
    lm[40:45] = np.nan
    e = motion_energy(lm, clip.t_ms, [1280, 720], [15, 16, "root"], 0.28)
    assert np.isfinite(e).all()
