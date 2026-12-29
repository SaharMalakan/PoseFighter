"""Laufsteuerung per Vor-/Zurücklehnen: synthetische Verläufe von d (Rumpflängen)."""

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
    screen_direction,
)
from posefighter.core.normalization import FeatureExtractor
from posefighter.core.synthetic import DEMO_SEGMENTS, frames, standing_pose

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


def test_direct_switch_back_to_forward():
    outs = run(make(), profile((0, 0.3), (-0.5, 0.15), (0.5, 0.15), (0, 0.3)))
    assert taps(outs) == [-1, 1]
    outs = run(make(), profile((0, 0.3), (-0.5, 1.0), (0.5, 1.0), (0, 0.3)))
    holds = [o.move_hold for o in outs]
    assert -1 in holds and 1 in holds
    i_last_back = max(i for i, h in enumerate(holds) if h == -1)
    assert holds[i_last_back + 1] in (0, 1)  # kein Hängenbleiben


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
    # laufendes Halten bleibt während der Sperre eingefroren, danach normal gewertet
    ctrl = make(gate_release_s=0.0)
    run(ctrl, profile((0, 0.3), (0.5, 0.6)))
    assert ctrl.state == HOLD
    outs = run(ctrl, profile((0.5, 0.2), (0.0, 0.2)), t0=1.0, ankle_lift=0.6)
    assert all(o.move_hold == 1 for o in outs)  # Tritt beim Laufen: läuft weiter
    outs = run(ctrl, profile((0.0, 0.2)), t0=2.0)
    assert outs[-1].move_hold == 0 and outs[-1].state == NEUTRAL


def test_early_press_runs_exactly_while_leaning_with_release_delay():
    ctrl = make(early_press=True, tap_press_ms=0, release_delay_s=0.08, hold_after_s=0.3)
    outs = run(ctrl, profile((0, 0.3), (0.5, 1.0), (0, 0.5)))
    holds = np.array([o.move_hold for o in outs])
    pressed = np.flatnonzero(holds == 1)
    assert pressed[0] == round(0.3 * FPS)  # sofort beim Lehnen
    assert (pressed[-1] + 1) / FPS == pytest.approx(1.3 + 0.08, abs=1.5 / FPS)  # + Puffer
    assert (np.diff(pressed) == 1).all() and taps(outs) == []  # durchgehend, ohne Klick
    events = [(o.event, o.event_dir) for o in outs if o.event]
    assert events == [("hold_start", 1), ("hold_end", 1)]
    # kurzes Lehnen = kurzer Schritt (Event mit Richtung für den Check)
    outs = run(make(early_press=True, tap_press_ms=0), profile((0, 0.3), (-0.5, 0.15), (0, 0.3)))
    assert 0 < sum(o.move_hold == -1 for o in outs) / FPS < 0.35
    assert [(o.event, o.event_dir) for o in outs if o.event] == [("tap", -1)]


def test_early_press_freezes_during_gate():
    ctrl = make(early_press=True, gate_release_s=0.0)
    outs = run(ctrl, profile((0, 0.3), (0.5, 0.5)))
    assert outs[-1].move_hold == 1
    outs = run(ctrl, profile((0.0, 0.3)), t0=1.0, root_vel_y=2.0)  # Sprung beim Laufen
    assert all(o.move_hold == 1 for o in outs)
    outs = run(make(early_press=True, gate_release_s=0.0), profile((0, 0.3), (0.5, 0.3)),
               ankle_lift=0.9)  # fmt: skip
    assert all(o.move_hold == 0 for o in outs)  # Lehnen während des Tritts startet nichts


def test_external_gate():
    ctrl = make()
    ctrl.set_external_gate(True)
    assert taps(run(ctrl, profile((0, 0.3), (0.5, 0.2), (0, 0.3)))) == []
    ctrl.set_external_gate(False)
    assert taps(run(ctrl, profile((0, 0.3), (0.5, 0.2), (0, 0.3)), t0=5.0)) == [1]


@pytest.mark.parametrize("yaw", [0, 180])  # Blick im Bild nach rechts bzw. links
def test_forward_lean_is_plus_one_for_both_facings(yaw):
    ext, cal, ctrl = FeatureExtractor(), Calibrator(), make()
    outs = []
    stand, forward = standing_pose(yaw_deg=yaw), standing_pose(yaw_deg=yaw, lean=0.5)
    for i, lm in enumerate([stand] * 70 + [forward] * 6 + [stand] * 10):
        m = ext.measure(lm, True, int(i * 1e9 / FPS), (1280, 720))
        if cal.update(m, True):
            ext.set_calibration(cal.result)
            ctrl.set_baseline(cal.result.head_baseline, m.t_s)
        f = ext.features(lm, m, i, (1280, 720))
        outs.append(ctrl.update(m.t_s, f["head_offset"], calibrated=cal.result is not None))
    assert taps(outs) == [1]


def test_screen_direction_follows_facing():
    # Blick im ungespiegelten Bild nach rechts = in der gespiegelten Anzeige nach links
    assert screen_direction(+1, facing=1) == -1 and screen_direction(-1, facing=1) == 1
    assert screen_direction(+1, facing=-1) == 1  # umgedreht: vor zeigt jetzt nach rechts
    assert screen_direction(+1, facing=1, mirror=False) == 1
    assert screen_direction(0, facing=-1) == 0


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
    """Synthetischer Ablauf im Profil: Klick vor, Halten zurück, Schlag/Sprung/Tritt ohne
    Auslösen, Umdrehen (Blickrichtung wechselt, kein Laufen), Klick vor in die andere
    Bildrichtung, Abwesenheit → Neukalibrierung, Klick zurück (echter One-Euro-Filter)."""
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
                ctrl.set_baseline(cal.result.head_baseline, m.t_s)
        f = ext.features(lm, m, i, (1280, 720))
        out = ctrl.update(
            m.t_s,
            f["head_offset"],
            pose_ok=valid,
            calibrated=cal.result is not None,
            ankle_lift=f["ankle_lift"],
            root_vel_y=float(f["root_vel"][1]),
        )
        log.append((m.t_s, kind, out, f["facing"]))

    def in_lean(t_s: float, lean_seg) -> bool:  # Klick fällt beim Zurückkehren (Filterverzug)
        _, a, b = lean_seg
        return a <= t_s <= b + 0.25

    taps_ = [(t_s, o.move_tap, facing) for t_s, _, o, facing in log if o.move_tap]
    assert [d for _, d, _ in taps_] == [1, 1, -1]  # vor, (lang zurück = Halten), vor, zurück
    expected = [leans[0], *leans[2:]]
    assert all(in_lean(t_s, lean) for (t_s, _, _), lean in zip(taps_, expected, strict=True))
    # Nach dem Umdrehen zeigt „vor“ in die andere Bildrichtung
    assert [screen_direction(d, facing) for _, d, facing in taps_[:2]] == [-1, 1]
    hold_idx = [i for i, (_, _, o, _) in enumerate(log) if o.move_hold == -1]
    assert len(hold_idx) / FPS >= 0.6  # langes Zurücklehnen → halten …
    assert hold_idx == list(range(hold_idx[0], hold_idx[-1] + 1))  # … ohne Unterbrechung
    assert all(in_lean(log[i][0], leans[1]) for i in hold_idx)
    assert all(o.move_hold != 1 for _, _, o, _ in log)
    for kind in ("punch", "jump", "kick", "turn", "absent"):
        assert all(o.move_hold == 0 and o.move_tap == 0 for _, k, o, _ in log if k == kind), kind
    assert any(o.state == GATED for _, k, o, _ in log if k == "kick")
    assert cal.count == 2  # Neukalibrierung nach der Abwesenheit
    assert cal.result.facing == -1  # neue Person schaut in die andere Richtung
    assert all(o.state in (PENDING, HOLD, NEUTRAL, GATED, CALIBRATING) for _, _, o, _ in log)


def test_config_from_dict_nested_gate():
    cfg = LocomotionConfig.from_dict(
        {"enter_threshold": 0.4, "gate": {"ankle_lift": 0.5, "root_vel_y": 2.0, "release_s": 0.1}}
    )
    assert cfg.enter_threshold == 0.4 and cfg.gate_ankle_lift == 0.5
    assert cfg.gate_root_vel_y == 2.0 and cfg.gate_release_s == 0.1


@pytest.mark.parametrize("yaw", [0, 180])
def test_synthetic_lean_amount_matches_offset(yaw):
    ext = FeatureExtractor()
    lm = standing_pose(yaw_deg=yaw, lean=-0.4)
    m = ext.measure(lm, True, 0, (1280, 720))
    f = ext.features(lm, m, 0, (1280, 720))
    assert f["head_offset"] == pytest.approx(-0.4, abs=0.03)


def _check_run(chk, events):
    """Synthetische ``locomotion``-Signale: (t_s, dict) nacheinander, gibt die Pieptöne zurück."""
    return [t for t, loco in events if chk.update(t, {"state": "neutral", **loco})]


def test_lean_check_counts_steps_and_false_triggers():
    from posefighter.core.locomotion import LeanCheck

    chk = LeanCheck.load("protocols/check.yml")
    assert [s.kind for s in chk.steps] == ["calibrate", "lean", "lean", "hold", "hold", "quiet"]
    assert not chk.update(0.0, {"state": "calibrating"})
    tap_f, tap_b = {"event": "tap", "event_dir": 1}, {"event": "tap", "event_dir": -1}
    beeps = _check_run(chk, [(0.1, {})])  # kalibriert → Schritt 2
    assert beeps == [0.1] and chk.status()["counter"] == "0/3"
    _check_run(chk, [(1.0, tap_f), (2.0, tap_b), (3.0, tap_f)])  # zurück = Fehlauslösung
    assert chk.status()["counter"] == "2/3" and chk.status()["false"] == 1
    assert _check_run(chk, [(4.0, tap_f)]) == [4.0]  # 3/3 → Piep, nächster Schritt
    _check_run(chk, [(5.0 + i, tap_b) for i in range(3)])
    # Halten vor: zu früh losgelassen zählt nicht, 2 s gehalten zählt
    hold = {"event": "hold_start", "event_dir": 1, "state": "hold"}
    _check_run(chk, [(10.0, hold), (11.0, {"state": "hold", "lean_duration_s": 1.0}),
                     (11.1, {"event": "hold_end"})])  # fmt: skip
    assert chk.status()["counter"] == "0/1"
    assert _check_run(chk, [(12.0, hold), (14.0, {"state": "hold", "lean_duration_s": 2.0})])
    _check_run(chk, [(15.0, {**hold, "event_dir": -1}), (17.0, {"lean_duration_s": 2.1})])
    assert chk.step.kind == "quiet"
    _check_run(chk, [(18.0, tap_f), (21.9, {})])  # Klick im Ruhe-Schritt = Fehlauslösung
    assert not chk.finished
    assert _check_run(chk, [(22.1, {})]) and chk.finished
    assert chk.status()["summary"] == ["Erkannt 8/8", "Fehlauslösungen 2"]


def test_lean_check_counts_held_lean_in_lean_step():
    from posefighter.core.locomotion import LeanCheck

    chk = LeanCheck.load("protocols/check.yml")
    chk.update(0.0, {"state": "neutral"})  # kalibriert → „3× nach vorne lehnen“
    chk.update(1.0, {"state": "hold", "event": "hold_start", "event_dir": 1})  # länger gelehnt
    chk.update(2.0, {"state": "neutral", "event": "tap", "event_dir": 1})  # kurz gelehnt
    st = chk.status()
    assert st["false"] == 0 and st["counter"] == "2/3"
    chk.update(3.0, {"state": "hold", "event": "hold_start", "event_dir": -1})
    assert chk.status()["false"] == 1  # falsche Richtung bleibt eine Fehlauslösung


# ------------------------------------------------------------------ Bestätigung durch das Netz


class FakeNet:
    """Statt des Aktionsnetzes: P(lean) je Bild vorgeben."""

    def __init__(self, p_lean):
        self.p_lean = iter(p_lean)

    def reset(self):
        pass

    def update(self, t_ms, feats, head_baseline=0.0):
        p = next(self.p_lean)
        return {"label": "lean" if p > 0.5 else "crouch", "prob": max(p, 1 - p),
                "probs": {"lean": p, "crouch": 1 - p}}  # fmt: skip


def _run_module(monkeypatch, d, p_lean=None, **net):
    """Kopfversatz ``d`` je Bild durch ``LocomotionModule.step`` (config.yml, ohne Glättung);
    ``p_lean=None``: kein Netz geladen."""
    from posefighter.config import load_config
    from posefighter.modules.locomotion import LocomotionModule

    def load(self, cfg):
        self.classifier = None if p_lean is None else FakeNet(p_lean)

    monkeypatch.setattr(LocomotionModule, "_load_classifier", load)
    cfg = load_config()
    cfg["collect"]["beep"] = False
    cfg["locomotion"]["one_euro"] = NO_SMOOTH
    cfg["locomotion"]["net_confirm"].update(net)
    module = LocomotionModule()
    module.start({"config": cfg})
    cal = {"state": "done", "count": 1, "result": {"head_baseline": 0.0}}
    outs = []
    for i, v in enumerate(d):
        feats = {"ts_ns": round((1 + i / FPS) * 1e9), "head_offset": float(v), "valid": True}
        data = {"features": feats, "pose_status": "ok", "calibration": cal}
        outs.append(module.step(data)["locomotion"])
    return outs


def test_net_confirm_blocks_walking_without_lean(monkeypatch):
    d = profile((0, 0.3), (0.5, 1.0), (0, 0.5))  # Kopf vorn wie beim Ducken
    outs = _run_module(monkeypatch, d, np.full(len(d), 0.1))
    assert {o["move_hold"] for o in outs} == {0} and not any(o["event"] for o in outs)
    mid = outs[round(0.8 * FPS)]
    assert mid["direction"] == 1 and not mid["confirmed"]  # Anzeige: gedimmter Pfeil
    assert (mid["enter_threshold"], mid["exit_threshold"]) == (0.22, 0.13)
    assert outs[-1]["confirmed"]


@pytest.mark.parametrize("sign", [1, -1])
def test_net_confirm_once_is_enough_until_back(monkeypatch, sign):
    d = sign * profile(
        (0, 0.3), (0.25, 1.0), (0, 0.5), (0.25, 0.5)
    )  # 0,25 < 0,30: tiefere Schwelle
    p = np.full(len(d), 0.1)
    on = round(0.8 * FPS)
    p[on] = 0.5  # genau ein Bild, danach fällt P(lean) wieder
    outs = _run_module(monkeypatch, d, p)
    holds = np.array([o["move_hold"] for o in outs])
    walking = np.flatnonzero(holds == sign)
    assert walking[0] == on and (np.diff(walking) == 1).all()
    assert (walking[-1] + 1) / FPS == pytest.approx(1.3 + 0.08, abs=1.5 / FPS)  # bis zurück
    assert set(holds) == {0, sign}  # das nächste Lehnen braucht eine neue Bestätigung
    events = [(i, o["event"], o["event_dir"]) for i, o in enumerate(outs) if o["event"]]
    assert events == [(on, "hold_start", sign), (round(1.3 * FPS), "hold_end", sign)]


@pytest.mark.parametrize("case", ["kein Netz", "abgeschaltet"])
def test_without_net_confirm_as_before(monkeypatch, case):
    d = profile((0, 0.3), (0.25, 0.5), (0.5, 1.0), (0.2, 0.3), (0, 0.5))
    off = {} if case == "kein Netz" else {"p_lean": np.zeros(len(d)), "enabled": False}
    outs = _run_module(monkeypatch, d, **off)
    ref = run(make(early_press=True), d, t0=1.0)
    assert [o["move_hold"] for o in outs] == [o.move_hold for o in ref]
    assert [o["event"] for o in outs] == [o.event for o in ref]
    assert outs[0]["enter_threshold"] == 0.30 and outs[0]["exit_threshold"] == 0.18
    assert all(o["confirmed"] for o in outs)
