"""Seitenwechsel aus dem Spielbild: ohne Bildschirm, synthetische 256-px-Bilder."""

from __future__ import annotations

import numpy as np
import pytest

from posefighter.core.screen_side import (
    AUTO,
    OFF,
    UNSURE,
    WAIT,
    ScreenSide,
    SideConfig,
    SideTracker,
    status_text,
)

W, H = 256, 144
BG = (90, 90, 90)  # ruhiger grauer Hintergrund (Training Stage)
BLUE = (200, 80, 20)  # BGR: meine Figur
RED = (30, 40, 200)  # BGR: CPU


def frame(x_mine: float | None, x_cpu: float | None, grey: bool = False, colors=(BLUE, RED)):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BG
    img[:20] = (40, 160, 200)  # bunter Streifen oben (HUD), damit das Bild Sättigung hat
    for x, col in ((x_mine, colors[0]), (x_cpu, colors[1])):
        if x is not None:
            c = int(x * W)
            img[55:125, max(c - 10, 0) : c + 10] = col
    if grey:
        g = img.mean(axis=2, keepdims=True).astype(np.uint8)
        img = np.repeat(g, 3, axis=2)
    return img


def start_round(tr: SideTracker, t0: float, colors=(BLUE, RED)) -> float:
    """Kampfbilder (Sättigung aufbauen), graues Bild, dann Figuren an den Startplätzen."""
    t = t0
    for _ in range(5):
        tr.step(t, frame(0.2, 0.8, colors=colors))
        t += 0.125
    tr.step(t, frame(0.2, 0.8, grey=True, colors=colors))
    t += 0.125
    for _ in range(4):
        tr.step(t, frame(0.2, 0.8, colors=colors))
        t += 0.125
    return t


def test_round_start_learns_colors_and_sets_start_side():
    tr = SideTracker(SideConfig())
    assert tr.step(0.0, frame(0.2, 0.8))["status"] == WAIT
    tr.side = "right"
    t = start_round(tr, 0.1)
    out = tr.step(t, frame(0.2, 0.8))
    assert out["status"] == AUTO and out["side"] == "left" and tr.rounds == 1
    assert out["x_mein"] < 0.3 and out["x_cpu"] > 0.7


def test_swap_switches_after_two_checks_only():
    tr = SideTracker(SideConfig())
    t = start_round(tr, 0.0)
    assert tr.step(t, frame(0.8, 0.2))["side"] == "left"  # 1. Prüfung: noch nicht
    out = tr.step(t + 0.125, frame(0.8, 0.2))
    assert out["side"] == "right" and out.get("switched")
    assert tr.step(t + 0.25, frame(0.8, 0.2))["side"] == "right"


def test_overlap_does_not_switch():
    tr = SideTracker(SideConfig())
    t = start_round(tr, 0.0)
    for i in range(5):
        out = tr.step(t + i * 0.125, frame(0.52, 0.48))
        assert out["status"] == UNSURE and out["side"] == "left"


def test_same_colors_unsure():
    tr = SideTracker(SideConfig())
    t = start_round(tr, 0.0, colors=(BLUE, BLUE))
    out = tr.step(t, frame(0.8, 0.2, colors=(BLUE, BLUE)))
    assert out["status"] == UNSURE and out["side"] == "left"


def test_motion_contradiction_blocks_switch():
    cfg = SideConfig()
    tr = SideTracker(cfg)
    t = start_round(tr, 0.0)
    # Ich halte rechts (+1), aber „meine“ Farbe läuft nach links → Bewegung widerspricht
    x = 0.4
    for _ in range(12):
        tr.step(t, frame(x, 0.8), held_dir=1)
        x -= 0.03
        t += 0.125
    assert tr.votes < cfg.vote_block
    out = tr.step(t, frame(0.8, 0.2))
    out = tr.step(t + 0.125, frame(0.8, 0.2))
    assert out["status"] == UNSURE and out["side"] == "left"


def test_motion_agrees_gives_positive_votes():
    tr = SideTracker(SideConfig())
    t = start_round(tr, 0.0)
    x = 0.2
    for _ in range(8):
        tr.step(t, frame(x, 0.8), held_dir=1)
        x += 0.03
        t += 0.125
    assert tr.votes > 0


def test_transition_pauses_decision():
    tr = SideTracker(SideConfig())
    t = start_round(tr, 0.0)
    out = tr.step(t, frame(0.8, 0.2), change=0.5)  # Bildsprung (Effekt/Zwischensequenz)
    assert out["state"] == "transition" and out["side"] == "left"


def test_black_goes_off_without_exception():
    tr = SideTracker(SideConfig(black_off_s=1.0))
    t = start_round(tr, 0.0)
    black = np.zeros((H, W, 3), np.uint8)
    for i in range(12):
        out = tr.step(t + i * 0.125, black)
    assert out["status"] == OFF
    assert status_text(out, "on") == "SIDE OFF (NO IMAGE) – F8"


def test_manual_f8_resets_votes():
    tr = SideTracker(SideConfig())
    start_round(tr, 0.0)
    tr.votes = -3.0
    tr.manual("right")
    assert tr.side == "right" and tr.votes == 0.0


def test_status_texts():
    assert status_text({"status": AUTO, "side": "right"}, "on") == "SIDE AUTO ON · RIGHT"
    assert status_text({"status": AUTO, "side": "right"}, "shadow") == "SIDE SHADOW → RIGHT"
    assert status_text({"status": UNSURE}, "on") == "SIDE UNSURE"
    assert status_text({"status": WAIT}, "shadow") == "SIDE WAIT"
    assert status_text({"status": AUTO}, "off") == ""


class FakeGrabber:
    def __init__(self, frames):
        self.frames = list(frames)

    def grab(self):
        if not self.frames:
            raise RuntimeError("ACCESS_LOST")
        return self.frames.pop(0), True

    def release(self):
        pass


def test_screen_side_off_on_error_and_retry():
    t = [0.0]
    made = []

    def factory():
        made.append(1)
        if len(made) == 1:
            raise RuntimeError("Spielfenster nicht gefunden")
        return FakeGrabber([frame(0.2, 0.8)])

    ss = ScreenSide(SideConfig(mode="shadow", retry_s=5.0), factory, clock=lambda: t[0])
    assert ss.step_once() is None and ss.poll()["status"] == OFF
    t[0] = 1.0
    assert ss.step_once() is None and len(made) == 1  # wartet bis zum neuen Versuch
    t[0] = 5.5
    assert ss.step_once()["status"] == WAIT  # Bild da, noch kein Rundenstart
    t[0] = 5.6
    assert ss.step_once() is None and ss.poll()["status"] == OFF  # Ausnahme → OFF, kein Absturz


def test_from_dict_validates():
    with pytest.raises(ValueError):
        SideConfig.from_dict({"mode": "maybe"})
    assert SideConfig.from_dict({"mode": True}).mode == "on"  # YAML: on ohne Anführungszeichen
    assert SideConfig.from_dict({"mode": False}).mode == "off"
    cfg = SideConfig.from_dict({"start_boxes": {"left": [0.1, 0.3], "right": [0.7, 0.9]}})
    assert cfg.start_boxes["left"] == (0.1, 0.3)
