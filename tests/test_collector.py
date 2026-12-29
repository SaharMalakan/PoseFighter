"""Simulierte Aufnahmesitzungen (synthetische Posen, ohne Kamera/Qt)."""

import json

import numpy as np
import pytest
import yaml
from conftest import standing_pose

from posefighter.core.clip_io import load_clip, load_meta
from posefighter.core.collector import DONE, Collector, CollectorConfig
from posefighter.dataset_index import build_manifest

LABELS = ["idle", "lean", "jump", "crouch", "punch", "kick", "block", "special"]
FPS = 30.0
CAL = {"state": "done", "count": 1, "progress": 1.0, "result": {"torso_len": 0.28, "hip_y": 0.56}}


def _pose(i: int, valid: bool = True, feet_vis: float = 0.95) -> dict:
    lm = standing_pose(dx=0.0005 * np.sin(i / 5))
    lm[[27, 28, 29, 30, 31, 32], 3] = feet_vis
    if not valid:
        lm[:] = np.nan
    return {
        "lm_img": lm,
        "lm_world": np.zeros((33, 3), np.float32),
        "valid": valid,
        "ts_ns": int(1e12 + i * 1e9 / FPS),
        "frame_idx": i,
        "image_size": [1280, 720],
    }


def _collector(tmp_path, protocol: dict | str, **kw) -> Collector:
    if isinstance(protocol, dict):
        path = tmp_path / f"{protocol['name']}.yml"
        path.write_text(
            yaml.safe_dump(protocol, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        protocol = str(path)
    cfg = CollectorConfig(
        participant="P99",
        protocol=protocol,
        out_dir=str(tmp_path / "raw"),
        participants_file=str(tmp_path / "participants.csv"),
        beep=False,
        **kw,
    )
    return Collector(cfg, LABELS, context={"pose_model": "full", "num_poses": 1, "mirrored": True})


def _run(col: Collector, frames: int, start: int = 0, status_fn=None, pose_fn=None):
    for i in range(start, start + frames):
        status = status_fn(i) if status_fn else "ok"
        pose = pose_fn(i) if pose_fn else _pose(i, valid=status != "none")
        col.update(pose["ts_ns"] / 1e9, pose, status, CAL, {"new": True})
        if col.finished:
            return i
    return start + frames


SMALL = {
    "name": "mini",
    "mode": "clips",
    "countdown_s": 0.5,
    "pause_between_s": 0.2,
    "break_every": 3,
    "break_s": 1.0,
    "shuffle": False,
    "seed": 1,
    "defaults": {"pre_roll_s": 0.5, "duration_s": 1.0},
    "classes": {
        "punch": {"reps": 2, "variants": ["left", "right"], "instruction": "Schlag"},
        "lean": {"reps": 2, "variants": ["forward_tap", "back_hold"], "instruction": "Lehnen"},
    },
}


def test_full_clip_session(tmp_path):
    col = _collector(tmp_path, SMALL, done_hold_s=0.5, ready_s=0.3)
    _run(col, 30 * 40)
    assert col.finished and col.state == DONE
    files = sorted(col.session_dir.glob("*.npz"))
    assert len(files) == 4 and col.counts == {"ok": 4, "auto_rejected": 0, "discarded": 0}
    metas = [load_meta(f) for f in files]
    assert [m["label"] for m in metas] == ["punch", "punch", "lean", "lean"]
    m = metas[0]
    assert m["clip_id"].startswith("P99_") and m["clip_id"].endswith("_0000_punch_left")
    assert m["mode"] == "clip" and m["status"] == "ok" and m["participant"] == "P99"
    assert abs(m["cue_frame"] - 0.5 * FPS) <= 1  # GO nach pre_roll
    assert m["fps_measured"] == pytest.approx(FPS, rel=0.02)
    assert m["calibration"]["torso_len"] == 0.28 and m["pose_model"] == "full"
    assert metas[3]["lean_dir"] == "back" and metas[3]["lean_type"] == "hold"
    assert "detected_taps" in metas[2] and "git_commit" in m
    clip = load_clip(files[0])
    assert clip.lm_img.shape[1:] == (33, 5) and abs(len(clip) - 1.0 * FPS) <= 2
    session = json.loads((col.session_dir / "session.json").read_text(encoding="utf-8"))
    assert session["counts"]["ok"] == 4 and session["protocol"]["name"] == "mini"
    col.finish()
    session = json.loads((col.session_dir / "session.json").read_text(encoding="utf-8"))
    assert session["aborted"] is False and session["ended_at"]
    assert "P99" in (tmp_path / "participants.csv").read_text(encoding="utf-8")
    df = build_manifest(tmp_path / "raw", tmp_path / "manifest.csv", tmp_path / "ann.csv")
    assert len(df) == 4 and set(df["review_status"]) == {"pending"}


def test_leaving_discards_and_requeues(tmp_path):
    col = _collector(tmp_path, SMALL, done_hold_s=0.5, ready_s=0.3)
    # Person verlässt während der ersten Aufnahme für 1 s das Bild
    i = 0
    while col.state != "record":
        i = _run(col, 1, start=i)
    i = _run(col, 30, start=i, status_fn=lambda _: "none")
    assert col.counts["discarded"] == 1 and col.state == "wait_ready"
    assert not list(col.session_dir.glob("*.npz"))  # nichts Halbes gespeichert
    _run(col, 30 * 40, start=i)
    assert col.finished and col.counts["ok"] == 4


def test_auto_reject_with_retries(tmp_path):
    proto = {**SMALL, "classes": {"jump": {"reps": 1, "instruction": "Springen"}}}
    col = _collector(tmp_path, proto, done_hold_s=0.5, ready_s=0.3, max_retries=2)
    _run(col, 30 * 30, pose_fn=lambda i: _pose(i, feet_vis=0.1))  # Füße nie sichtbar
    metas = [load_meta(f) for f in sorted(col.session_dir.glob("*.npz"))]
    assert len(metas) == 3  # Original + 2 Wiederholungen
    assert all(
        m["status"] == "auto_rejected" and m["reject_reason"] == "Füße nicht im Bild" for m in metas
    )
    assert [m["retry"] for m in metas] == [0, 1, 2]
    assert col.finished


def test_sequence_session(tmp_path):
    proto = {
        "name": "seqtest",
        "mode": "sequence",
        "countdown_s": 0.5,
        "duration_s": 12,
        "cue_classes": ["punch", "lean"],
        "cue_interval_s": [1.5, 2.0],
        "cue_variants": {"punch": ["left", "right"], "lean": ["forward_tap", "back_hold"]},
        "seed": 3,
    }
    col = _collector(tmp_path, proto, done_hold_s=0.5, ready_s=0.3)
    _run(col, 30 * 20)
    assert col.finished
    (meta,) = [load_meta(f) for f in col.session_dir.glob("*.npz")]
    assert meta["mode"] == "sequence" and meta["label"] == "sequence"
    assert len(meta["cues"]) == len(col.cues) >= 4
    first = meta["cues"][0]
    assert abs(first["t_ms"] - col.cues[0].t_s * 1000) < 40
    assert set(first) == {"frame_idx", "t_ms", "label", "variant"}


def test_free_session(tmp_path):
    proto = {
        "name": "freitest",
        "mode": "free",
        "countdown_s": 0.5,
        "duration_s": 6,
        "label": "idle",
        "prompts": ["Winken", "Strecken"],
        "prompt_every_s": 2,
    }
    col = _collector(tmp_path, proto, done_hold_s=0.5, ready_s=0.3)
    # Person geht zwischendurch kurz aus dem Bild – im Frei-Modus kein Abbruch
    _run(col, 30 * 12, status_fn=lambda i: "none" if 100 < i < 115 else "ok")
    assert col.finished
    (meta,) = [load_meta(f) for f in col.session_dir.glob("*.npz")]
    assert meta["mode"] == "free" and meta["label"] == "idle" and meta["status"] == "ok"
    assert [p["text"] for p in meta["prompts"]][:3] and len(meta["prompts"]) == 3


def test_status_signal_has_cue_fields(tmp_path):
    col = _collector(tmp_path, SMALL, ready_s=0.3)
    seen = set()
    first_countdown = None
    for i in range(30 * 6):
        p = _pose(i)
        st = col.update(p["ts_ns"] / 1e9, p, "ok", CAL, {})
        seen.add(st["state"])
        if st["state"] == "countdown" and first_countdown is None:
            first_countdown = st
        if st.get("go"):
            seen.add("go")
    assert {"wait_ready", "countdown", "record", "go"} <= seen
    assert first_countdown["title"] == "PUNCH" and first_countdown["countdown"] >= 1
    assert first_countdown["clip_text"].startswith("Clip 1/4 · punch (left)")


def _raise_hand(lm: np.ndarray, above_nose: float) -> np.ndarray:
    """Rechtes Handgelenk ``above_nose`` Rumpflängen über die Nase (Bild-y zeigt nach unten)."""
    lm = lm.copy()
    torso = abs((lm[11, 1] + lm[12, 1]) / 2 - (lm[23, 1] + lm[24, 1]) / 2)
    lm[16, 1] = lm[0, 1] - above_nose * torso
    return lm


def test_hand_raised_detects_only_arm_over_head():
    from posefighter.core.collector import hand_raised

    stand = standing_pose()
    assert not hand_raised(stand)
    assert not hand_raised(_raise_hand(stand, 0.0))  # Block: Hände vor dem Gesicht
    assert hand_raised(_raise_hand(stand, 0.8))  # Arm gestreckt über dem Kopf
    hidden = _raise_hand(stand, 0.8)
    hidden[16, 3] = 0.1  # Handgelenk nicht sichtbar
    assert not hand_raised(hidden)
    both = _raise_hand(stand, 0.8)
    both[15, 1] = both[16, 1]
    assert (hand_raised(stand), hand_raised(_raise_hand(stand, 0.8)), hand_raised(both)) == (
        0,
        1,
        2,
    )
    both[16, 3] = 0.1  # von der Seite verdeckt: zählt mit, solange die vordere Hand sichtbar ist
    assert hand_raised(both) == 2
    both[16, 1] = both[0, 1] - 0.01  # knapp über der Nase reicht für die zweite Hand …
    assert hand_raised(both) == 2
    both[16, 1] = both[0, 1] + 0.01  # … darunter nicht
    assert hand_raised(both) == 1
    both[15, 3] = 0.1
    assert hand_raised(both) == 0


def test_gesture_start_and_stop(tmp_path):
    proto = {**SMALL, "defaults": {"pre_roll_s": 0.5, "duration_s": 3.0}}
    col = _collector(tmp_path, proto, done_hold_s=0.5, ready_s=0.3, gesture=True)
    hand_up: set[int] = set()

    def pose_fn(i):
        pose = _pose(i)
        if i in hand_up:
            pose["lm_img"] = _raise_hand(pose["lm_img"], 0.8)
        return pose

    i = _run(col, 60, pose_fn=pose_fn)
    assert col.state == "hold" and not list(col.session_dir.glob("*.npz"))  # wartet auf Start
    hand_up.update(range(i, i + 40))  # 1,3 s Hand hoch → Start (nur einmal)
    i = _run(col, 40, start=i, pose_fn=pose_fn)
    assert col.state != "hold"
    while col.state != "record":
        i = _run(col, 1, start=i, pose_fn=pose_fn)
    hand_up.update(range(i, i + 35))  # Stopp während des Clips → verwerfen
    i = _run(col, 35, start=i, pose_fn=pose_fn)
    assert col.state == "hold" and col.counts["discarded"] == 1
    assert not list(col.session_dir.glob("*.npz"))
    hand_up.update(range(i + 10, i + 45))  # Hand senken, wieder heben → weiter
    i = _run(col, 45, start=i, pose_fn=pose_fn)
    _run(col, 30 * 40, start=i, pose_fn=pose_fn)
    assert col.finished and col.counts["ok"] == 4


def test_status_has_counter_per_class(tmp_path):
    col = _collector(tmp_path, SMALL, done_hold_s=0.5, ready_s=0.3)
    assert col.status()["class_count"] == "1/2"  # erster Schlag von 2
    i = 0
    while col.counts["ok"] < 1:
        i = _run(col, 1, start=i)
    assert col.current.label == "punch" and col.status()["class_count"] == "2/2"


def test_rounds_create_separate_sessions(tmp_path):
    proto = {**SMALL, "classes": {"jump": {"reps": 1, "instruction": "Springen"}}}
    col = _collector(tmp_path, proto, done_hold_s=0.3, ready_s=0.3, rounds=2, round_break_s=1.0)
    first = col.session_dir
    i = 0
    while col.state != "round_break":
        i = _run(col, 1, start=i)
    assert col.status()["round"] == "2/2" and col.status()["break_remaining_s"] > 0.5
    _run(col, 30 * 30, start=i)
    assert col.finished and col.session_dir != first
    for d in (first, col.session_dir):
        assert len(list(d.glob("*.npz"))) == 1 and (d / "session.json").exists()


def test_go_after_full_countdown_recording_starts_hidden(tmp_path):
    """„LOS!“ kommt nach countdown_s; der Vorlauf läuft unsichtbar im Countdown mit."""
    proto = {**SMALL, "countdown_s": 2.0, "defaults": {"pre_roll_s": 1.0, "duration_s": 2.0}}
    col = _collector(tmp_path, proto, ready_s=0.3)
    t_count = t_rec = t_go = None
    for i in range(30 * 8):
        p = _pose(i)
        t = p["ts_ns"] / 1e9
        st = col.update(t, p, "ok", CAL, {})
        if st["state"] == "countdown" and t_count is None:
            t_count = t
        if st["state"] == "record" and t_rec is None:
            t_rec = t
        if st["state"] == "record" and st.get("armed"):
            assert st["countdown"] == 1 and st["record_progress"] == 0.0  # noch kein Balken
        if st.get("go") and t_go is None:
            t_go = t
            break
    assert t_go - t_count == pytest.approx(2.0, abs=0.05)
    assert t_go - t_rec == pytest.approx(1.0, abs=0.05)
