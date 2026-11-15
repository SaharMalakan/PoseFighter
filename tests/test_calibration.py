import numpy as np
import pytest
from conftest import standing_pose

from posefighter.core import landmarks as L
from posefighter.core.calibration import COLLECTING, DONE, WAITING, CalibrationConfig, Calibrator
from posefighter.core.normalization import FeatureExtractor, aspect_xy, torso_length

SIZE = (1280, 720)
DT = 33_333_333  # ns, 30 FPS


def _feed(cal, ext, poses, ok=True, t0=0):
    changed = []
    for i, lm in enumerate(poses):
        m = ext.measure(lm, ok, t0 + i * DT, SIZE)
        changed.append(cal.update(m, ok))
    return changed


def test_calibrates_after_two_seconds_still():
    cal, ext = Calibrator(CalibrationConfig(seconds=2.0)), FeatureExtractor()
    rng = np.random.default_rng(0)
    poses = [standing_pose(dx=rng.normal(0, 0.0005)) for _ in range(70)]
    changed = _feed(cal, ext, poses)
    assert cal.state == DONE and sum(changed) == 1
    assert 58 <= changed.index(True) <= 62  # nach ~2 s (60 Frames)
    expected_l0 = float(torso_length(aspect_xy(standing_pose(), SIZE)))
    assert cal.result.torso_len == pytest.approx(expected_l0, rel=0.01)
    assert cal.result.hip_y == pytest.approx(0.56, abs=0.002)
    assert abs(cal.result.head_baseline) < 0.02
    assert cal.result.facing == 1


def test_calibrates_despite_realistic_jitter():
    # Jedes Landmark zittert unabhängig (σ = 0.002 Bildanteile, typisch für MediaPipe bei 30 FPS).
    # Die Bild-zu-Bild-Geschwindigkeit liegt dann oft über 0.6 Rumpflängen/s – Ruhe wird
    # deshalb über die Drift geprüft, nicht über die Rohgeschwindigkeit.
    cal, ext = Calibrator(), FeatureExtractor()
    rng = np.random.default_rng(3)
    poses = []
    for _ in range(90):
        lm = standing_pose()
        lm[:, :2] += rng.normal(0, 0.002, (33, 2)).astype(np.float32)
        poses.append(lm)
    changed = _feed(cal, ext, poses)
    assert cal.state == DONE and changed.index(True) <= 66


@pytest.mark.parametrize("yaw", [0, 180])
def test_baseline_captures_personal_posture_in_facing_direction(yaw):
    cal, ext = Calibrator(), FeatureExtractor()
    _feed(cal, ext, [standing_pose(yaw_deg=yaw, lean=0.1)] * 70)  # Kopf leicht vorne
    assert cal.result.head_baseline == pytest.approx(0.1, abs=0.01)
    assert cal.result.facing == (1 if yaw == 0 else -1)


def test_fighting_stance_is_the_baseline_but_bending_over_is_not():
    cal, ext = Calibrator(), FeatureExtractor()
    _feed(cal, ext, [standing_pose(lean=0.25)] * 70)  # Kampfhaltung: Kopf 0,25 vor der Hüfte
    assert cal.result.head_baseline == pytest.approx(0.25, abs=0.01)
    cal, ext = Calibrator(), FeatureExtractor()
    _feed(cal, ext, [standing_pose(lean=0.8)] * 90)  # vornübergebeugt (z. B. Schuh binden)
    assert cal.result is None and "vorbeugen" in cal.message


def test_frontal_stance_asks_for_profile():
    cal, ext = Calibrator(), FeatureExtractor()
    _feed(cal, ext, [standing_pose(yaw_deg=90)] * 90)  # Gesicht zur Kamera
    assert cal.result is None and "seitlich" in cal.message


def test_moving_restarts_collection():
    cal, ext = Calibrator(CalibrationConfig(max_velocity=0.6)), FeatureExtractor()
    # Person läuft seitlich (0.05 Bildbreiten pro Frame ≈ 6 Rumpflängen/s)
    _feed(cal, ext, [standing_pose(dx=0.05 * (i % 2)) for i in range(70)])
    assert cal.state == COLLECTING and cal.result is None


def test_head_wobble_restarts():
    cal, ext = Calibrator(CalibrationConfig(max_head_spread=0.05)), FeatureExtractor()
    poses = []
    for i in range(80):
        lm = standing_pose()
        lm[list(L.HEAD), 0] += 0.02 * np.sign(np.sin(i / 2))  # Kopf wackelt
        poses.append(lm)
    _feed(cal, ext, poses)
    assert cal.result is None


def test_short_absence_keeps_long_absence_resets():
    cal, ext = Calibrator(CalibrationConfig(recalibrate_after_absence_s=3.0)), FeatureExtractor()
    _feed(cal, ext, [standing_pose()] * 70)
    assert cal.state == DONE
    t = 70 * DT
    nan = np.full((33, 5), np.nan, np.float32)
    _feed(cal, ext, [nan] * 30, ok=False, t0=t)  # 1 s weg
    assert cal.state == DONE
    changed = _feed(cal, ext, [nan] * 100, ok=False, t0=t + 30 * DT)  # > 3 s weg
    assert any(changed) and cal.state == WAITING and cal.result is None
    _feed(cal, ext, [standing_pose()] * 70, t0=t + 200 * DT)  # neue Person
    assert cal.state == DONE and cal.count == 2


def test_status_signal():
    cal = Calibrator()
    st = cal.status()
    assert st["state"] == WAITING and st["progress"] == 0.0 and st["result"] is None
