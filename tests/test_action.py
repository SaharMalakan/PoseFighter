"""Fenster für das Aktionsnetz: unabhängig von der Bildrate, Maske für fehlende Daten."""

from __future__ import annotations

import itertools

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


def _game(keys=KEYS, projectile=None, **actions):
    from posefighter.core.action import GameController, KeyOutput

    clock = FakeClock()
    sender = FakeSender(clock)
    out = KeyOutput(sender, watchdog_s=0.4, clock=clock)
    return GameController(keys, actions, out, projectile), out, sender, clock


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
    """Nach set_side drücken Block-Pose und Zurücklehnen die andere Taste."""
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


# ------------------------------------------------------------------ Spielprofile, Super, Tastentest

GAMES = ("sf6", "sf6_classic", "sfa3")


def _main_module():
    """main.py liegt neben dem Paket und ist nicht installiert → über den Pfad laden."""
    import importlib.util

    from posefighter.paths import PROJECT_ROOT

    spec = importlib.util.spec_from_file_location("posefighter_main", PROJECT_ROOT / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _start_config(monkeypatch, *argv):
    """Config wie beim Start: einmal für die Modulauswahl, einmal im SignalHub-ConfigParser."""
    mod = _main_module()
    monkeypatch.setattr("sys.argv", ["main.py", *argv])
    parser = mod.build_parser()
    config_parser = mod.ConfigParser(parser)
    parser.set_defaults(cfg=str(mod.PROJECT_ROOT / "config.yml"))
    mod.apply_game_profile(parser)
    return mod.resolve_config(parser), config_parser.start({})["config"]


def _profile_keys(name):
    from posefighter.config import load_config, profile_overrides, set_nested

    cfg = load_config()
    for key, value in profile_overrides(cfg, "game_profiles", name).items():
        set_nested(cfg, key, value)
    return cfg["keys"]


def _run(game, out, clock, seconds, **kw):
    """Uhr in 2-ms-Schritten weiter, alle 30 ms ein Bild; liefert alle gedrückten Mengen."""
    seen = []
    act = kw.get("act", _act("idle"))
    for i in range(round(seconds / 0.002)):
        clock.t = round(clock.t + 0.002, 3)
        if i % 15 == 14:
            game.update(clock.t, act, kw.get("move", 0), True, True, turned=kw.get("turned", False))
        out.tick()
        if not seen or seen[-1] != out.pressed:
            seen.append(set(out.pressed))
    return seen


def test_profile_default_is_sf6_and_reaches_signalhub(monkeypatch):
    for cfg in _start_config(monkeypatch):
        assert cfg["game"] == "sf6" and cfg["keys"]["window_title"] == "Street Fighter 6"
        assert (cfg["keys"]["punch"], cfg["keys"]["kick"], cfg["keys"]["sp"]) == ("j", "k", "i")
        assert cfg["keys"]["super_steps"] == [["sp", "heavy"]]
        assert cfg["side_auto"]["mode"] == "shadow"


def test_profile_sfa3_same_keys_as_before(monkeypatch):
    for cfg in _start_config(monkeypatch, "--game", "sfa3"):
        k = cfg["keys"]
        old = {"up": "w", "down": "s", "left": "a", "right": "d", "punch": "k", "kick": "space",
               "window_title": "CapcomArcade2ndStadium", "player_side": "left", "tap_ms": 60,
               "jump_ms": 100, "step_ms": 33, "watchdog_s": 0.4}  # fmt: skip
        assert {n: k[n] for n in old} == old
        assert k["super_steps"] == [["down"], ["down", "forward"], ["forward"], ["down"],
                                    ["down", "forward"], ["forward", "punch"]]  # fmt: skip
        assert "sp" not in k and cfg["side_auto"]["mode"] == "off"


def test_cli_beats_profile_and_unknown_profile_fails(monkeypatch, capsys):
    for cfg in _start_config(monkeypatch, "--game", "sfa3", "--side_auto.mode", "on"):
        assert cfg["side_auto"]["mode"] == "on" and cfg["keys"]["kick"] == "space"
    with pytest.raises(SystemExit):
        _start_config(monkeypatch, "--game", "tekken")
    assert "sf6, sf6_classic, sfa3" in capsys.readouterr().err


def test_config_readable_with_windows_codepage():
    """SignalHub öffnet config.yml ohne encoding → einzelne Zeichen brechen den Start ab."""
    from posefighter.config import DEFAULT_CONFIG

    DEFAULT_CONFIG.read_bytes().decode("cp1252")


def test_steps_without_key_raise():
    from posefighter.core.action import GameController, KeyOutput

    for steps in ({"super_steps": [["sp", "heavy"]]}, {"hadouken_steps": [["quatsch"]]}):
        with pytest.raises(ValueError, match="keine Taste"):
            GameController({**KEYS, **steps}, {}, KeyOutput(None))
    keys = {k: v for k, v in _profile_keys("sf6").items() if k != "kick"}
    game, out, _, _ = _game(keys)  # fehlende Taste = nicht belegt, kein Fehler
    game.update(0.0, _act("kick"), 0, True, True)
    game.update(0.03, _act("kick"), 0, True, True)
    assert out.pressed == set() and game.last_event is None


@pytest.mark.parametrize("action, keys", [("special", {"i"}), ("super", {"i", "k"})])
@pytest.mark.parametrize("before", ["laufen", "block", "ducken", "sprung", "tritt"])
def test_sf6_special_and_super_run_alone(before, action, keys):
    """Richtung + Spezial wäre in Modern ein anderer Angriff, Schwer + Spezial die Super."""
    game, out, _, clock = _game(_profile_keys("sf6"), impulse_frames=1)
    act = _act({"block": "block", "ducken": "crouch", "sprung": "jump", "tritt": "kick"}.get(
        before, "idle"))  # fmt: skip
    move = 1 if before == "laufen" else 0
    game.update(0.0, act, move, True, True)
    assert out.pressed  # Taste liegt noch an, wenn die Folge beginnt
    clock.t = 0.03
    game.update(clock.t, act, move, True, True)
    assert out.play(game.sequence(action), exclusive=True)
    assert out.pressed == keys
    assert not out.play(game.sequence("kick"))  # solange sie läuft, startet keine andere
    assert not out.play(game.sequence("super"), exclusive=True)
    for ms in range(2, 58, 2):
        clock.t = 0.03 + ms / 1000
        out.set_hold({"d", "s"})
        out.tick()
        assert out.pressed == keys
    clock.t = 0.03 + 0.062
    out.tick()
    assert out.pressed == {"d", "s"}  # danach gelten wieder die Halte-Tasten


@pytest.mark.parametrize("turned_s, keys", [(0.4, {"i"}), (1.0, {"i", "k"})])
def test_sf6_projectile_runs_alone_in_game(turned_s, keys):
    """Derselbe Fall über update(): Block (zurück halten) ruht während Hadouken und Super."""
    game, out, _, clock = _game(_profile_keys("sf6"), impulse_frames=1)
    block = _act("block", turned=True)
    assert {"a"} in _run(game, out, clock, turned_s, act=block, turned=True)
    push = _act("punch", turned=True)
    push["probs"]["block"] = 0.9  # Block wird weiter erkannt
    seen = _run(game, out, clock, 0.12, act=push, move=-1, turned=True)
    assert seen[0] == {"a"} and keys in seen and seen[-1] == {"a"}
    assert all(s in ({"a"}, keys) for s in seen)


@pytest.mark.parametrize("turned_s, event", [(0.4, "HADOUKEN"), (1.0, "SUPER")])
def test_module_passes_turned_to_game(monkeypatch, turned_s, event):
    from types import SimpleNamespace

    from posefighter.modules.locomotion import LocomotionModule

    monkeypatch.setattr("posefighter.core.action.foreground_title", lambda: "Street Fighter 6")
    game, _, _, clock = _game(_profile_keys("sf6"), impulse_frames=1)
    module = SimpleNamespace(game=game, hotkeys=SimpleNamespace(poll=list), side_auto=None,
                             _window_title="street fighter 6", _fg_title=None)  # fmt: skip
    feats = {"ts_ns": 1, "turned": True}
    for act in (_act("idle"), _act("punch", turned=True)):
        status = LocomotionModule._game_step(module, clock.t, feats, act, {}, True)
        clock.t += turned_s
    assert status["event"] == event


@pytest.mark.parametrize("name", GAMES)
def test_never_forward_and_back(name):
    rng = np.random.default_rng(0)
    labels = ("idle", "lean", "jump", "crouch", "punch", "kick", "block", "special")
    game, out, _, clock = _game(_profile_keys(name), impulse_frames=1)
    fired = set()
    for _ in range(400):
        turned = bool(rng.random() < 0.5)
        act = _act(str(rng.choice(labels)), 0.95, turned)
        for pressed in _run(game, out, clock, 0.06, act=act, move=int(rng.integers(-1, 2)),
                            turned=turned):  # fmt: skip
            assert not {"a", "d"} <= pressed
        fired.add(game.last_event)
        if rng.random() < 0.05:
            game.toggle_side()
    assert {"punch", "kick", "jump", "HADOUKEN"} <= fired


@pytest.mark.parametrize(
    "turned_s, projectile, expected",
    [(0.4, {"charge_s": 0.8}, "HADOUKEN"), (1.0, {"charge_s": 0.8}, "SUPER"),
     (1.0, {"charge_s": 0.8, "super": False}, "HADOUKEN")],
)  # fmt: skip
@pytest.mark.parametrize("name", GAMES)
def test_charged_super(name, turned_s, projectile, expected):
    game, out, sender, clock = _game(_profile_keys(name), projectile, impulse_frames=1)
    _run(game, out, clock, 0.5)
    _run(game, out, clock, turned_s, turned=True)
    before = len(sender.events)
    st = game.update(clock.t + 0.01, _act("punch", turned=True), 0, True, True, turned=True)
    assert st["event"] == expected
    assert (st["charge"] is None) == (projectile.get("super") is False)
    _run(game, out, clock, 0.3, turned=True)
    downs = [k for _, k, d in sender.events[before:] if d]
    steps = game.super_steps if expected == "SUPER" else game.hadouken_steps
    button = game.phys("punch")
    if name == "sf6":
        assert downs == (["i", "k"] if expected == "SUPER" else ["i"])
    else:  # ↘ → →: „vor“ bleibt liegen, wird also nicht noch einmal gedrückt
        assert downs == [*("sdsd" if expected == "SUPER" else "sd"), button]
    assert downs[-1] in {game.phys(x) for x in steps[-1]}
    # danach neu aufladen: der nächste Stoß direkt hinterher ist wieder ein Hadouken
    st = game.update(clock.t + 0.01, _act("punch", turned=True), 0, True, True, turned=True)
    assert st["event"] == "HADOUKEN"
    assert game.update(clock.t + 0.02, _act("idle"), 0, True, True)["charge"] is None


def _keytest(name, titles):
    from posefighter.core.action import run_keytest

    keys = _profile_keys(name)
    game, out, sender, clock = _game(keys)
    said = []

    def sleep(s):
        for _ in range(max(1, round(s / 0.002))):
            clock.t += 0.002
            out.tick()

    done = run_keytest(
        game, keys["window_title"], lambda: titles(clock.t), said.append, clock, sleep
    )
    return done, said, sender, out


def test_keytest_sends_nothing_without_game_window():
    done, said, sender, _ = _keytest("sf6", lambda t: "Editor")
    assert not done and sender.events == [] and "Editor" in said[-1]
    done, _, sender, out = _keytest("sf6", lambda t: "Street Fighter 6" if t < 5.2 else "Editor")
    assert not done and out.pressed == set()  # Fenster weg → sofort alles los
    assert [k for _, k, d in sender.events if d] == ["d"]


@pytest.mark.parametrize(
    "name, downs",
    [("sf6", ["d", "a", "s", "w", "j", "k", "i", "i", "k", "a"]),
     ("sf6_classic", [*"daswi", "k", *"sdi", *"sdsdi", "a"]),
     ("sfa3", [*"daswk", "space", *"sdk", *"sdsdk", "a"])],
)  # fmt: skip
def test_keytest_runs_every_action(name, downs):
    done, said, sender, out = _keytest(name, lambda t: "Street Fighter 6 CapcomArcade2ndStadium")
    assert done and out.pressed == set()
    assert [k for _, k, d in sender.events if d] == downs
    starts = [s for s in said if s.startswith("jetzt: ")]
    assert len(starts) == 9
    if name == "sf6":
        assert starts[4] == "jetzt: SCHLAG → j = Mittel"


@pytest.mark.parametrize("name", GAMES)
def test_readme_has_key_table(name, capsys):
    from posefighter.core.action import main
    from posefighter.paths import PROJECT_ROOT

    assert main(["--keytest", "--table", "--game", name]) == 0
    assert capsys.readouterr().out.strip() in (PROJECT_ROOT / "README.md").read_text("utf-8")


# ------------------------------------------------------------------ Pause-Geste


def _hands_up(n):
    """Synthetische Pose mit ``n`` Handgelenken 0,8 Rumpflängen über der Nase."""
    from posefighter.core.landmarks import LEFT_WRIST, NOSE, RIGHT_WRIST, hip_mid, shoulder_mid
    from posefighter.core.synthetic import standing_pose

    lm = standing_pose()
    torso = abs(shoulder_mid(lm)[1] - hip_mid(lm)[1])
    for w in (LEFT_WRIST, RIGHT_WRIST)[:n]:
        lm[w, 1] = lm[NOSE, 1] - 0.8 * torso
    return lm


@pytest.fixture
def play_module(monkeypatch):
    """LocomotionModule mit Spielsteuerung, ohne Kamera, Hotkeys und echte Tasten."""
    from types import SimpleNamespace

    from posefighter.config import load_config
    from posefighter.modules.locomotion import LocomotionModule

    monkeypatch.setattr("posefighter.core.action.foreground_title", lambda: "Street Fighter 6")
    monkeypatch.setattr(LocomotionModule, "_load_classifier", lambda self, cfg: None)
    module = LocomotionModule()
    module.start({"config": load_config()})
    module.classifier = SimpleNamespace(update=lambda *_: _act("block"), reset=lambda: None)
    module.game, out, _, clock = _game(_profile_keys("sf6"), impulse_frames=1)
    module.hotkeys = SimpleNamespace(poll=list)
    cal = {"state": "done", "count": 1, "result": {"head_baseline": 0.0}}
    module._window_title = "street fighter 6"

    def run(seconds, lm, valid=True):
        """``seconds`` lang dieselbe Pose bei 30 FPS; liefert je Bild (paused, Fortschritt)."""
        seen = []
        for _ in range(round(seconds * 30)):
            clock.t += 1 / 30
            feats = {"ts_ns": round(clock.t * 1e9), "head_offset": 0.0, "valid": True}
            pose = {"lm_img": lm, "valid": valid}
            data = {"features": feats, "pose": pose, "pose_status": "ok", "calibration": cal}
            st = module.step(data)["locomotion"]["game"]
            seen.append((st["paused"], st["gesture_progress"]))
        return seen

    return SimpleNamespace(run=run, game=module.game, out=out)


def _toggles(seen, before=False):
    states = [before, *(p for p, _ in seen)]
    return sum(a != b for a, b in itertools.pairwise(states))


def test_pause_gesture_toggles_once_and_releases_keys(play_module):
    m = play_module
    m.run(0.2, _hands_up(0))
    assert m.out.pressed == {"a"}  # Block hält zurück
    seen = m.run(1.6, _hands_up(2))
    assert _toggles(seen) == 1 and m.game.paused and m.out.pressed == set()
    progress = [g for _, g in seen]
    assert 0.6 < progress[30] < 0.75 and progress[-1] == 0.0  # nach 1 s zwei Drittel, dann aus
    assert _toggles(m.run(5.0, _hands_up(2)), before=True) == 0  # Hände bleiben oben: nur einmal


def test_pause_gesture_needs_both_hands_long_enough(play_module):
    m = play_module
    assert _toggles(m.run(3.0, _hands_up(1))) == 0  # eine Hand
    assert _toggles(m.run(1.0, _hands_up(2))) == 0  # zu kurz
    m.run(0.3, _hands_up(0))
    assert _toggles(m.run(1.0, _hands_up(2))) == 0  # zählt nach dem Senken neu
    m.run(0.3, _hands_up(0))
    assert _toggles(m.run(3.0, _hands_up(2), valid=False)) == 0  # keine Person


def test_pause_gesture_resumes_after_lock(play_module):
    m = play_module
    m.run(1.6, _hands_up(2))
    m.run(0.3, _hands_up(0))
    assert _toggles(m.run(1.6, _hands_up(2)), before=True) == 0  # noch in der 2-s-Sperre
    seen = m.run(1.8, _hands_up(2))
    assert _toggles(seen, before=True) == 1 and not m.game.paused  # auch aus der Pause heraus


def test_pause_gesture_survives_short_dropouts(play_module):
    m = play_module
    seen = m.run(1.4, _hands_up(2)) + m.run(0.15, _hands_up(1))  # hintere Hand kurz verloren
    assert _toggles(seen) == 0 and seen[-1][1] > 0.9  # schaltet nur, wenn beide oben sind
    assert _toggles(m.run(0.1, _hands_up(2))) == 1


def test_pause_gesture_ignores_camera_gap():
    game, _, _, _ = _game()
    assert not any(game.update_gesture(t, 2) for t in (0.0, 2.0, 2.03))  # dazwischen kein Bild


def test_pause_gesture_can_be_switched_off():
    game, _, _, _ = _game(pause_gesture=False)
    assert not any(game.update_gesture(i / 30, 2) for i in range(90)) and not game.paused
    game, _, _, _ = _game(pause_gesture_hold_s=0.5)
    assert sum(game.update_gesture(i / 30, 2) for i in range(90)) == 1 and game.paused
