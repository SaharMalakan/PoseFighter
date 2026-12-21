"""Fenster für das Aktionsnetz: unabhängig von der Bildrate, Maske für fehlende Daten."""

from __future__ import annotations

import numpy as np
import pytest

from posefighter.core.action import WINDOW_POINTS, feature_names, frame_features, make_window
from posefighter.core.normalization import normalize_sequence
from posefighter.core.synthetic import Segment, frames

SEGS = [
    Segment("stand", 1.0),
    Segment("punch", 0.5),
    Segment("stand", 0.5),
    Segment("kick", 1.0),
    Segment("stand", 1.0),
]


def _features(fps: float) -> tuple[np.ndarray, np.ndarray]:
    lm = np.stack([lm for _, lm in frames(SEGS, fps, noise=0.0)])
    # Die Synthetik tastet jeden Frame in seiner Mitte ab ((i + 0,5) / fps) – Zeitstempel passend
    t = (np.arange(len(lm)) + 0.5) * 1000.0 / fps
    feats = normalize_sequence(lm, t, [1280, 720], scale=0.28, standing_hip_y=0.56)
    return t, frame_features(feats)


def test_feature_names_match_columns() -> None:
    _, f = _features(30.0)
    assert f.shape[1] == len(feature_names())


def test_window_nearly_same_at_16_and_30_fps() -> None:
    t30, f30 = _features(30.0)
    t16, f16 = _features(16.0)
    ends = np.array([1100.0, 1250.0, 1400.0, 2200.0, 2500.0, 2800.0])  # Schlag, Tritt
    w30, m30 = make_window(t30, f30, ends)
    w16, m16 = make_window(t16, f16, ends)
    assert w30.shape == w16.shape == (len(ends), WINDOW_POINTS, f30.shape[1])
    assert m30.all() and m16.all()
    assert np.abs(w30 - w16).max() < 0.08  # Rumpflängen; Bewegungen selbst ~0,7
    # zum Vergleich: Fenster im Stand vs. im Schlag unterscheiden sich deutlich
    stand, _ = make_window(t30, f30, 900.0)
    assert np.abs(w30[1] - stand).max() > 0.5


def test_scalar_equals_batch_and_uses_np_interp() -> None:
    t, f = _features(30.0)
    batch, mask = make_window(t, f, t)
    one, one_mask = make_window(t, f, float(t[40]))
    np.testing.assert_array_equal(batch[40], one)
    np.testing.assert_array_equal(mask[40], one_mask)
    tq = np.linspace(t[40] - 500.0, t[40], WINDOW_POINTS)
    np.testing.assert_allclose(one[:, 3], np.interp(tq, t, f[:, 3]), atol=1e-6)


def test_mask_before_start_and_nan_are_zero() -> None:
    t = np.arange(30) * 1000.0 / 30
    f = np.ones((30, 2))
    f[20:23] = np.nan  # ungültige Frames
    w, m = make_window(t, f, 100.0)  # Fenster beginnt vor dem ersten Frame
    assert not m[0] and m[-1]
    assert (w[~m] == 0).all() and (w[m] == 1).all()
    w, m = make_window(t, f, t[25])
    assert not m.all() and np.isfinite(w).all()
    assert (w[~m] == 0).all()


def test_resolve_action_projectile_only_when_turned():
    from posefighter.core.action import resolve_action

    assert resolve_action("special", turned=False) == "idle"  # im Profil nie Projektil
    assert resolve_action("punch", turned=False) == "punch"
    assert resolve_action("punch", turned=True) == "special"  # gedreht: Schlag = Projektil
    assert resolve_action("special", turned=True) == "special"
    assert resolve_action("idle", turned=True, push=True) == "special"  # Regel-Stoß
    assert resolve_action("idle", turned=True) == "idle"
    assert resolve_action("kick", turned=True) == "kick"


def test_velocity_window_and_live_classifier_match_offline(tmp_path):
    """Live (Frame für Frame, Puffer) = offline (ganzer Clip): Fenster mit Geschwindigkeit und
    die Ausgabe des Netzes."""
    import json

    import torch

    from posefighter.core.action import ActionClassifier, ActionNet

    lm = np.stack([lm for _, lm in frames(SEGS, 30.0, noise=0.0)])
    t = (np.arange(len(lm)) + 0.5) * 1000.0 / 30.0
    feats = normalize_sequence(lm, t, [1280, 720], scale=0.28, standing_hip_y=0.56)
    f = frame_features(feats)
    nj = f.shape[1] - 5
    w, m = make_window(t, f, t[40], n_vel=nj)
    assert w.shape == (WINDOW_POINTS, f.shape[1] + nj) and m.all()
    step = 500.0 / (WINDOW_POINTS - 1)
    tq = t[40] + np.linspace(-500.0 - step, 0.0, WINDOW_POINTS + 1)
    x3 = np.interp(tq, t, f[:, 3])
    np.testing.assert_allclose(w[:, f.shape[1] + 3], np.diff(x3) / (step / 1000), atol=1e-3)

    torch.manual_seed(0)
    net = ActionNet(f.shape[1] + nj + 1, 3)
    torch.save(net.state_dict(), tmp_path / "model.pt")
    meta = {
        "classes": ["idle", "punch", "kick"],
        "mean": [0.0] * f.shape[1],
        "std": [1.0] * f.shape[1],
        "window": {"window_s": 0.5, "n_points": WINDOW_POINTS, "n_vel": nj},
        "model": {"channels": 64, "kernel": 3, "dilations": [1, 2, 4]},
    }
    (tmp_path / "model.json").write_text(json.dumps(meta), encoding="utf-8")
    clf = ActionClassifier(tmp_path)
    keys = ("joints_norm", "root_vel", "root_height", "head_offset", "ankle_lift")
    for i in range(len(t)):
        live = clf.update(t[i], {k: feats[k][i] for k in keys})
    wb, mb = make_window(t, f, t[-1:], n_vel=nj)
    x = np.concatenate([wb, mb[..., None].astype(np.float32)], axis=-1).transpose(0, 2, 1)
    with torch.no_grad():
        p = torch.softmax(clf.net(torch.from_numpy(np.ascontiguousarray(x))), 1)[0].numpy()
    np.testing.assert_allclose(list(live["probs"].values()), p, atol=1e-5)


# ------------------------------------------------------------------ Teil C: Spielsteuerung


class FakeSender:
    """Statt SendInput: merkt sich (Zeit, Taste, gedrückt)."""

    def __init__(self, clock):
        self.clock = clock
        self.events: list[tuple[float, str, bool]] = []

    def send(self, changes):
        self.events += [(self.clock(), k, d) for k, d in changes]


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


KEYS = {"up": "up", "down": "down", "left": "left", "right": "right", "punch": "s", "kick": "x",
        "tap_ms": 60, "jump_ms": 100, "step_ms": 33}  # fmt: skip


def _game(**actions):
    from posefighter.core.action import GameController, KeyOutput

    clock = FakeClock()
    sender = FakeSender(clock)
    out = KeyOutput(sender, watchdog_s=0.4, clock=clock)
    return GameController(KEYS, actions, out), out, sender, clock


def _act(label, p=0.9, turned=False):
    from posefighter.core.action import resolve_action

    probs = {
        c: 0.0 for c in ("idle", "lean", "jump", "crouch", "punch", "kick", "block", "special")
    }
    probs[label] = p
    return {"label": label, "prob": p, "probs": probs, "action": resolve_action(label, turned)}


def test_key_mapping_and_side_switch_releases_all():
    game, out, _, _ = _game()
    game.update(0.0, _act("idle"), move_hold=1, person_ok=True, focused=True)
    assert out.pressed == {"right"}  # links stehend: vor = rechts
    game.update(0.03, _act("block"), move_hold=1, person_ok=True, focused=True)
    assert out.pressed == {"left"}  # Block = zurück, hat Vorrang vor „vor“
    game.toggle_side()
    assert out.pressed == set()  # F8: sofort alles los
    game.update(0.06, _act("idle"), move_hold=1, person_ok=True, focused=True)
    assert out.pressed == {"left"}  # rechts stehend: vor = links
    game.update(0.09, _act("crouch"), move_hold=-1, person_ok=True, focused=True)
    assert out.pressed == {"down", "right"}  # Ducken + zurück


def test_set_side_flips_block_and_lean_back():
    """Prompt 07: nach set_side drücken Block-Pose und Zurücklehnen die andere Taste."""
    game, out, _, _ = _game()
    game.update(0.0, _act("block"), move_hold=0, person_ok=True, focused=True)
    assert out.pressed == {"left"} and game.held_screen_dir() == -1
    game.set_side("left")  # keine Änderung → nichts loslassen
    assert out.pressed == {"left"}
    game.set_side("right")
    assert out.pressed == set()
    game.update(0.03, _act("block"), move_hold=0, person_ok=True, focused=True)
    assert out.pressed == {"right"} and game.held_screen_dir() == 1
    game.update(0.06, _act("idle"), move_hold=-1, person_ok=True, focused=True)
    assert out.pressed == {"right"}  # Zurücklehnen = zurück = rechts
    assert not game.busy


def test_release_all_on_focus_loss_pause_no_person_and_watchdog():
    game, out, _, clock = _game()
    for kw in ({"focused": False}, {"person_ok": False}):
        game.update(0.0, _act("crouch"), move_hold=1, person_ok=True, focused=True)
        assert out.pressed == {"down", "right"}
        game.update(0.03, _act("crouch"), 1, **{"person_ok": True, "focused": True, **kw})
        assert out.pressed == set()
    game.toggle_pause()
    game.update(0.06, _act("crouch"), move_hold=1, person_ok=True, focused=True)
    assert out.pressed == set() and game.paused
    game.toggle_pause()
    game.update(0.09, _act("crouch"), move_hold=1, person_ok=True, focused=True)
    clock.t = 0.5  # kein neues Bild mehr (Kamera weg) → Wachhund
    out.tick()
    assert out.pressed == set()


def test_impulse_two_frames_once_then_lock():
    game, out, sender, clock = _game(impulse_threshold=0.7, impulse_frames=2, lock_s=0.3)
    game.update(0.00, _act("punch", 0.9), 0, True, True)
    assert out.pressed == set()  # erst ein Frame
    game.update(0.03, _act("punch", 0.9), 0, True, True)
    assert out.pressed == {"s"}
    for i in range(2, 10):  # Schlag bleibt erkannt → kein zweites Auslösen
        clock.t = i * 0.03
        game.update(clock.t, _act("punch", 0.9), 0, True, True)
    assert [e for e in sender.events if e[2]] == [(0.0, "s", True)]
    game.update(0.31, _act("idle"), 0, True, True)
    game.update(0.33, _act("punch", 0.9), 0, True, True)
    game.update(0.36, _act("punch", 0.9), 0, True, True)  # abgerissen + Sperre vorbei → neu
    assert sum(1 for e in sender.events if e[2]) == 2
    game.update(0.40, _act("kick", 0.6), 0, True, True)
    game.update(0.43, _act("kick", 0.6), 0, True, True)  # unter der Schwelle
    assert "x" not in out.pressed


def test_projectile_sequence_timing_only_when_turned():
    game, out, sender, clock = _game()
    game.update(0.00, _act("punch", 0.9, turned=True), 0, True, True)  # gedreht: Schlag = Projektil
    game.update(0.03, _act("punch", 0.9, turned=True), 0, True, True)
    while clock.t < 0.3:
        clock.t = round(clock.t + 0.002, 3)
        game.output.set_hold(set())  # Bilder laufen weiter (Wachhund)
        out.tick()
    # ↓ (33 ms) → ↓+→ (33 ms) → → + Schlag (60 ms) → los
    downs = [(t, k) for t, k, d in sender.events if d]
    ups = [(t, k) for t, k, d in sender.events if not d]
    assert [k for _, k in downs] == ["down", "right", "s"]
    assert downs[1][0] == pytest.approx(0.034, abs=0.003)
    assert downs[2][0] == pytest.approx(0.068, abs=0.005)
    assert "down" in [k for t, k in ups if abs(t - downs[2][0]) < 1e-9]  # ↓ los, wenn Schlag
    assert out.pressed == set() and max(t for t, _ in ups) < 0.2
    game2, _, sender2, _ = _game()
    for t in (0.0, 0.03, 0.06):
        game2.update(t, _act("special", 0.95), 0, True, True)  # Profil: nie Projektil
    assert sender2.events == []


def test_hold_hysteresis():
    from posefighter.core.action import ActionEvents

    ev = ActionEvents()
    for t, p, on in ((0, 0.45, False), (1, 0.55, True), (2, 0.4, True), (3, 0.34, False)):
        a = _act("crouch", p)
        ev.update(t, a)
        assert ("crouch" in ev.holds) == on


def test_unknown_key_name_raises():
    from posefighter.core.action import GameController, KeyOutput

    with pytest.raises(ValueError):
        GameController({**KEYS, "punch": "ü"}, {}, KeyOutput(FakeSender(FakeClock())))
