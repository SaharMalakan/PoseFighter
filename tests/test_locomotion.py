"""Laufsteuerung per Kopfneigung: synthetische Verläufe von d (Rumpflängen)."""

import itertools

import numpy as np
import pytest

from posefighter.core.calibration import Calibrator
from posefighter.core.locomotion import (
    CALIBRATING,
    GATED,
    HOLD,
    NEUTRAL,
    PENDING,
    HeadLeanController,
    LocomotionConfig,
)
from posefighter.core.normalization import FeatureExtractor
from posefighter.core.synthetic import DEMO_SEGMENTS, Segment, frames, lean, standing_pose

FPS = 30.0
NO_SMOOTH = {"min_cutoff": 1e3, "beta": 0.0, "d_cutoff": 1.0}  # Filter praktisch aus


def make(**kw) -> HeadLeanController:
    kw.setdefault("one_euro", NO_SMOOTH)
    return HeadLeanController(LocomotionConfig(**kw))


def profile(*parts: tuple[float, float]) -> np.ndarray:
    """Stückweise konstanter Verlauf: (Wert, Dauer in s)."""
    return np.concatenate([np.full(round(dur * FPS), val) for val, dur in parts])


def run(ctrl, values, t0=0.0, **kw):
    return [ctrl.update(t0 + i / FPS, float(v), **kw) for i, v in enumerate(values)]


def taps(outs):
    return [o.move_tap for o in outs if o.move_tap != 0]


def test_short_lean_gives_exactly_one_tap():
    outs = run(make(), profile((0, 0.5), (0.5, 0.2), (0, 0.5)))
    assert taps(outs) == [1]
    assert all(o.move_hold == 0 for o in outs)


def test_long_lean_holds_without_extra_tap():
    ctrl = make(hold_after_s=0.3)
    outs = run(ctrl, profile((0, 0.5), (-0.5, 1.5), (0, 0.5)))
    hold = np.array([o.move_hold for o in outs])
    assert taps(outs) == []
    assert set(hold) == {0, -1}
    first = int(np.argmax(hold == -1))
    start = round(0.5 * FPS)
    assert (first - start) / FPS == pytest.approx(0.3, abs=1.5 / FPS)  # Halten ab hold_after_s
    assert hold[start + round(1.4 * FPS)] == -1  # durchgehend
    assert hold[-1] == 0  # nach Rückkehr losgelassen
    events = [o.event for o in outs if o.event]
    assert events == ["hold_start", "hold_end"]


def test_hysteresis_no_flutter_at_threshold():
    rng = np.random.default_rng(0)
    # Rauschen um die Eintrittsschwelle: einmal hinein, dann zwischen exit und enter zittern
    noisy = 0.30 + rng.normal(0, 0.04, round(2 * FPS))
    noisy = np.clip(noisy, 0.19, None)  # bleibt über exit (0.18)
    outs = run(make(), np.r_[profile((0, 0.3)), noisy, profile((0, 0.3))])
    assert len(taps(outs)) + len({o.event for o in outs if o.event == "hold_start"}) == 1
    states = [o.state for o in outs]
    changes = sum(a != b for a, b in itertools.pairwise(states))
    assert changes <= 3  # neutral → pending → hold → neutral


def test_fast_alternation_and_tap_gap():
    seq = profile((0, 0.3), (0.5, 0.1), (0, 0.1), (-0.5, 0.1), (0, 0.1), (0.5, 0.1), (0, 0.3))
    outs = run(make(min_tap_gap_s=0.1), seq)
    assert taps(outs) == [1, -1, 1]
    # Entprellung: Klicks im Abstand 0.2 s; Abstand zum letzten *ausgelösten* Klick < 0.3 s
    # wird unterdrückt → 1. (t=0.4) und 3. (t=0.8) bleiben
    outs = run(make(min_tap_gap_s=0.3), seq)
    assert taps(outs) == [1, 1]


def test_direct_switch_left_to_right():
    outs = run(make(), profile((0, 0.3), (-0.5, 0.15), (0.5, 0.15), (0, 0.3)))
    assert taps(outs) == [-1, 1]
    outs = run(make(), profile((0, 0.3), (-0.5, 1.0), (0.5, 1.0), (0, 0.3)))
    holds = [o.move_hold for o in outs]
    assert -1 in holds and 1 in holds
    i_last_left = max(i for i, h in enumerate(holds) if h == -1)
    assert holds[i_last_left + 1] in (0, 1)  # kein Hängenbleiben


def test_early_press_presses_immediately_and_min_press_time():
    ctrl = make(early_press=True, tap_press_ms=200, hold_after_s=0.3)
    start = round(0.3 * FPS)
    outs = run(ctrl, profile((0, 0.3), (0.5, 2 / FPS), (0, 0.5)))  # nur 2 Frames geneigt
    holds = [o.move_hold for o in outs]
    assert holds[start] == 1  # sofort gedrückt
    pressed = sum(1 for h in holds if h == 1)
    assert pressed / FPS >= 0.2 - 1e-9  # frühestens nach tap_press_ms losgelassen
    assert taps(outs) == []  # der Druck ist der Klick
    assert holds[-1] == 0


def test_gating_blocks_new_lean_but_hold_ends_normally():
    ctrl = make(gate_release_s=0.0)
    seq = profile((0, 0.3), (0.5, 0.2), (0, 0.3))
    assert taps(run(ctrl, seq, ankle_lift=0.6)) == []  # Tritt: keine Neigung
    assert taps(run(make(gate_release_s=0.0), seq, root_vel_y=2.0)) == []  # Sprung
    outs = run(make(gate_release_s=0.0), seq, ankle_lift=0.6)
    assert any(o.state == GATED for o in outs)
    # laufendes Halten endet normal durch Rückkehr, auch wenn danach gesperrt ist
    ctrl = make(gate_release_s=0.0)
    run(ctrl, profile((0, 0.3), (0.5, 0.6)))
    assert ctrl.state == HOLD
    outs = run(ctrl, profile((0.5, 0.2), (0.0, 0.2)), t0=1.0, ankle_lift=0.6)
    assert outs[-1].move_hold == 0 and outs[-1].state in (NEUTRAL, GATED)


def test_external_gate():
    ctrl = make()
    ctrl.set_external_gate(True)
    assert taps(run(ctrl, profile((0, 0.3), (0.5, 0.2), (0, 0.3)))) == []
    ctrl.set_external_gate(False)
    assert taps(run(ctrl, profile((0, 0.3), (0.5, 0.2), (0, 0.3)), t0=5.0)) == [1]


def test_mirroring_head_right_in_display_is_plus_one():
    ext, cal, ctrl = FeatureExtractor(), Calibrator(), make()
    outs = []
    seq = [standing_pose()] * 70 + [lean(standing_pose(), 0.5, +1)] * 6 + [standing_pose()] * 10
    for i, lm in enumerate(seq):
        m = ext.measure(lm, True, int(i * 1e9 / FPS), (1280, 720))
        if cal.update(m, True):
            ext.set_calibration(cal.result)
            ctrl.set_baseline(cal.result.head_baseline_hip, m.t_s)
        f = ext.features(lm, m, i, (1280, 720))
        outs.append(ctrl.update(m.t_s, f["head_offset_hip"], calibrated=cal.result is not None))
    assert taps(outs) == [1]


def test_baseline_drifts_only_in_neutral():
    ctrl = make(baseline_ema_alpha=0.05)
    ctrl.set_baseline(0.0, 0.0)
    run(ctrl, profile((0.1, 3.0)))  # leichte Haltungsdrift (unter exit) → wird ausgeglichen
    assert ctrl.baseline == pytest.approx(0.1, abs=0.02)
    ctrl = make(baseline_ema_alpha=0.05)
    ctrl.set_baseline(0.0, 0.0)
    run(ctrl, profile((0.5, 3.0)))  # gehaltene Neigung → Baseline bleibt
    assert ctrl.baseline == pytest.approx(0.0, abs=1e-9)
    assert ctrl.state == HOLD


def test_tracking_loss_stops_immediately():
    ctrl = make()
    run(ctrl, profile((0, 0.3), (0.5, 0.6)))
    assert ctrl.state == HOLD
    out = ctrl.update(1.0, 0.5, pose_ok=False)
    assert out.move_hold == 0 and out.move_tap == 0
    out = ctrl.update(1.04, float("nan"))
    assert out.move_hold == 0
    # kein Phantom-Klick, wenn die Pose zurückkommt und der Kopf gerade ist
    assert taps(run(ctrl, profile((0, 0.3)), t0=1.1)) == []


def test_calibrating_and_off_give_zero():
    ctrl = make()
    out = ctrl.update(0.0, 0.8, calibrated=False)
    assert out.state == CALIBRATING and out.move_hold == 0
    off = make(mode="off")
    assert all(o.move_hold == 0 and o.move_tap == 0 for o in run(off, profile((0.8, 1.0))))


def test_end_to_end_synthetic_session():
    """Synthetischer Ablauf: Klick rechts, Halten links, Schlag/Sprung/Tritt ohne Auslösen,
    Abwesenheit → Neukalibrierung, Klick links (mit dem echten One-Euro-Filter)."""
    ext, cal = FeatureExtractor(), Calibrator()
    ctrl = HeadLeanController(LocomotionConfig())
    # Segmentfenster [Start, Ende) in Sekunden
    bounds, t = [], 0.0
    for seg in DEMO_SEGMENTS:
        n = max(1, round(seg.duration_s * FPS))
        bounds.append((seg, t, t + n / FPS))
        t += n / FPS
    leans = [(seg, a, b) for seg, a, b in bounds if seg.kind == "lean"]
    log = []
    for i, (kind, lm) in enumerate(frames(DEMO_SEGMENTS, FPS)):
        ts = int(i * 1e9 / FPS)
        valid = lm is not None
        lm = lm if valid else np.full((33, 5), np.nan, np.float32)
        m = ext.measure(lm, valid, ts, (1280, 720))
        if cal.update(m, valid):
            ext.set_calibration(cal.result)
            if cal.result:
                ctrl.set_baseline(cal.result.head_baseline_hip, m.t_s)
        f = ext.features(lm, m, i, (1280, 720))
        out = ctrl.update(
            m.t_s,
            f["head_offset_hip"],
            pose_ok=valid,
            calibrated=cal.result is not None,
            ankle_lift=f["ankle_lift"],
            root_vel_y=float(f["root_vel"][1]),
        )
        log.append((m.t_s, kind, out))

    def in_lean(t_s: float, lean_seg) -> bool:  # Klick fällt beim Zurückkehren (Filterverzug)
        _, a, b = lean_seg
        return a <= t_s <= b + 0.25

    tap_events = [(t_s, o.move_tap) for t_s, _, o in log if o.move_tap]
    assert [d for _, d in tap_events] == [1, -1]  # kurz rechts, (lang links = Halten), kurz links
    assert in_lean(tap_events[0][0], leans[0]) and in_lean(tap_events[1][0], leans[2])
    hold_idx = [i for i, (_, _, o) in enumerate(log) if o.move_hold == -1]
    assert len(hold_idx) / FPS >= 0.6  # langes Neigen → halten …
    assert hold_idx == list(range(hold_idx[0], hold_idx[-1] + 1))  # … ohne Unterbrechung
    assert all(in_lean(log[i][0], leans[1]) for i in hold_idx)
    assert all(o.move_hold != 1 for _, _, o in log)
    for kind in ("punch", "jump", "kick", "absent"):
        assert all(o.move_hold == 0 and o.move_tap == 0 for _, k, o in log if k == kind), kind
    assert any(o.state == GATED for _, k, o in log if k == "kick")
    assert cal.count == 2  # Neukalibrierung nach der Abwesenheit
    assert all(o.state in (PENDING, HOLD, NEUTRAL, GATED, CALIBRATING) for _, _, o in log)


def test_config_from_dict_nested_gate():
    cfg = LocomotionConfig.from_dict(
        {"enter_threshold": 0.4, "gate": {"ankle_lift": 0.5, "root_vel_y": 2.0, "release_s": 0.1}}
    )
    assert cfg.enter_threshold == 0.4 and cfg.gate_ankle_lift == 0.5
    assert cfg.gate_root_vel_y == 2.0 and cfg.gate_release_s == 0.1


def test_segment_lean_amount_matches_offset():
    ext = FeatureExtractor()
    lm = lean(standing_pose(), 0.4, -1)
    m = ext.measure(lm, True, 0, (1280, 720))
    f = ext.features(lm, m, 0, (1280, 720))
    assert f["head_offset_hip"] == pytest.approx(-0.4, abs=0.03)
    assert isinstance(Segment("stand", 1.0).kind, str)
