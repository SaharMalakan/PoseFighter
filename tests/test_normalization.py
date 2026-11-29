import numpy as np
import pytest
from conftest import standing_pose

from posefighter.core import landmarks as L
from posefighter.core import normalization as N
from posefighter.core.normalization import Calibration, FeatureConfig, FeatureExtractor

SIZE = (1280, 720)


def _scale(lm):
    return float(N.torso_length(N.aspect_xy(lm, SIZE)))


def test_translation_invariance():
    a = standing_pose()
    b = standing_pose(dx=0.13, dy=-0.07)
    np.testing.assert_allclose(
        N.normalize_joints(a, SIZE, _scale(a)), N.normalize_joints(b, SIZE, _scale(b)), atol=1e-6
    )


def test_scale_invariance():
    a = standing_pose(scale=1.0)
    b = standing_pose(scale=0.6)  # weiter weg von der Kamera
    assert _scale(b) == pytest.approx(0.6 * _scale(a), rel=1e-5)
    np.testing.assert_allclose(
        N.normalize_joints(a, SIZE, _scale(a)), N.normalize_joints(b, SIZE, _scale(b)), atol=1e-5
    )


def test_aspect_correction_circle_stays_circle():
    w, h = SIZE
    ang = np.linspace(0, 2 * np.pi, 33, endpoint=False)
    px = np.stack([640 + 200 * np.cos(ang), 360 + 200 * np.sin(ang)], axis=1)  # Kreis in Pixeln
    lm = np.zeros((33, 5))
    lm[:, 0], lm[:, 1] = px[:, 0] / w, px[:, 1] / h  # normierte, anisotrope Koordinaten
    xy = N.aspect_xy(lm, SIZE)
    r = np.linalg.norm(xy - xy.mean(axis=0), axis=1)
    np.testing.assert_allclose(r, 200 / h, rtol=1e-6)
    r_raw = np.linalg.norm(lm[:, :2] - lm[:, :2].mean(axis=0), axis=1)
    assert r_raw.std() > 0.01  # ohne Korrektur eine Ellipse


def test_y_up_and_hip_origin(stand):
    jn = N.normalize_joints(stand, SIZE, _scale(stand), joints=list(range(33)))
    np.testing.assert_allclose(0.5 * (jn[23] + jn[24]), [0, 0], atol=1e-6)
    assert jn[L.NOSE, 1] > 0 and jn[L.LEFT_ANKLE, 1] < 0  # Kopf oben, Füße unten
    np.testing.assert_allclose(np.linalg.norm(0.5 * (jn[11] + jn[12])), 1.0, atol=1e-6)


def test_nan_joint_stays_local(stand):
    lm = stand.copy()
    lm[L.LEFT_WRIST, :2] = np.nan
    jn = N.normalize_joints(lm, SIZE, _scale(lm), joints=list(range(33)))
    assert np.isnan(jn[L.LEFT_WRIST]).all()
    assert np.isfinite(np.delete(jn, L.LEFT_WRIST, axis=0)).all()


def test_vectorized_sequence_matches_frames():
    seq = np.stack([standing_pose(dx=0.01 * i, dy=-0.005 * i) for i in range(10)])
    t_ms = np.arange(10) * 33.3
    feats = N.normalize_sequence(seq, t_ms, SIZE, scale=0.2, standing_hip_y=0.56)
    assert feats["joints_norm"].shape == (10, 23, 2)
    for i in (0, 4, 9):
        np.testing.assert_allclose(
            feats["joints_norm"][i], N.normalize_joints(seq[i], SIZE, 0.2), atol=1e-9
        )
    # Hüfte bewegt sich nach rechts (+x) und oben (−y im Bild) → v_x > 0, v_y > 0
    assert np.all(feats["root_vel"][1:, 0] > 0) and np.all(feats["root_vel"][1:, 1] > 0)
    assert feats["root_height"][-1] > feats["root_height"][0]


def test_head_offset_in_facing_direction(stand):
    lm = stand.copy()
    lm[list(L.HEAD), 0] += 0.03  # Kopf im Bild nach rechts = in Blickrichtung (yaw 0)
    s = _scale(lm)
    expected = 0.03 * SIZE[0] / SIZE[1] / s  # in Rumpflängen, aspektkorrigiert
    assert N.head_offset(lm, SIZE, s, facing=1) == pytest.approx(expected)  # vorgelehnt
    assert N.head_offset(lm, SIZE, s, facing=-1) == pytest.approx(-expected)
    assert N.head_offset(stand, SIZE, s) == pytest.approx(0.0, abs=1e-6)


def test_facing_score_profile_and_frontal():
    right = N.facing_score(standing_pose(yaw_deg=0), SIZE)
    left = N.facing_score(standing_pose(yaw_deg=180), SIZE)
    frontal = N.facing_score(standing_pose(yaw_deg=90), SIZE)
    assert right > 0.2 and left == pytest.approx(-right, abs=1e-4)
    assert np.isnan(frontal)  # frontal: Blickrichtung unbestimmt
    nose_out = standing_pose(yaw_deg=90)
    nose_out[L.NOSE, 0] += 0.03  # frontal, Kopf leicht gedreht: trotzdem unbestimmt
    assert np.isnan(N.facing_score(nose_out, SIZE))
    # abgewandte Seite verdeckt (Profil): die sichtbare Seite reicht
    hidden = standing_pose()
    hidden[[i for i in range(33) if L.is_left(i)], 3] = 0.1
    assert N.facing_score(hidden, SIZE) > 0.2
    assert np.isnan(N.facing_score(standing_pose(visibility=0.1), SIZE))


def test_track_facing_hysteresis():
    scores = np.array([0.3, 0.05, -0.05, np.nan, -0.3, 0.0, 0.09, 0.3])
    np.testing.assert_array_equal(N.track_facing(scores, 0.1), [1, 1, 1, 1, -1, -1, -1, 1])
    assert N.next_facing(-1, 0.05, 0.1) == -1  # beim Umdrehen (frontal) bleibt die alte


def test_features_are_independent_of_facing():
    """Gleiche Bewegung, Person schaut im Bild nach rechts bzw. links → gleiche Merkmale."""
    t_ms = np.arange(4) * 33.3
    feats = []
    for yaw in (0, 180):
        seq = np.stack([standing_pose(yaw_deg=yaw, lean=0.1 * i, dx=0.01 * i) for i in range(4)])
        feats.append(N.normalize_sequence(seq, t_ms, SIZE, scale=0.28, standing_hip_y=0.56))
    a, b = feats
    np.testing.assert_array_equal(a["facing"], [1] * 4)
    np.testing.assert_array_equal(b["facing"], [-1] * 4)
    np.testing.assert_allclose(a["joints_norm"], b["joints_norm"], atol=1e-5)
    np.testing.assert_allclose(a["head_offset"], b["head_offset"], atol=1e-5)
    assert a["head_offset"][-1] == pytest.approx(0.3, abs=0.01)  # vorgelehnt
    # Hüfte wandert bei yaw 0 vorwärts, bei yaw 180 (gleiches dx) rückwärts
    assert a["root_vel"][1, 0] > 0 > b["root_vel"][1, 0]
    assert a["joints_norm"][0, 0, 0] > 0  # Nase vor der Hüfte


def test_ankle_lift_and_root_height(stand):
    lm = stand.copy()
    lm[L.LEFT_ANKLE, 1] -= 0.1  # Fuß angehoben
    s = _scale(lm)
    assert N.ankle_lift(lm, s) == pytest.approx(0.1 / s, rel=1e-5)
    jumped = standing_pose(dy=-0.05)
    assert N.root_height(jumped, s, 0.56) == pytest.approx(0.05 / s, rel=1e-4)


def _run_stream(seq, ext, t0_ns=0, dt_ns=33_333_333):
    out = []
    for i, lm in enumerate(seq):
        ts = t0_ns + i * dt_ns
        m = ext.measure(lm, True, ts, SIZE)
        out.append(ext.features(lm, m, i, SIZE))
    return out


def test_streaming_matches_offline_with_calibration():
    # Person schaut nach links (yaw 180): die Blickrichtung muss live wie offline folgen
    seq = np.stack(
        [standing_pose(dx=0.002 * np.sin(i / 3), yaw_deg=180, lean=0.1) for i in range(30)]
    )
    scale = _scale(seq[0])
    ext = FeatureExtractor(FeatureConfig())
    ext.set_calibration(Calibration(torso_len=scale, hip_y=0.56))
    stream = _run_stream(seq, ext)
    offline = N.normalize_sequence(
        seq, np.arange(30) * 33.333333, SIZE, scale=scale, standing_hip_y=0.56
    )
    for i in (0, 1, 15, 29):
        assert stream[i]["facing"] == offline["facing"][i] == -1
        np.testing.assert_allclose(stream[i]["joints_norm"], offline["joints_norm"][i], atol=1e-5)
        assert stream[i]["head_offset"] == pytest.approx(offline["head_offset"][i], abs=1e-6)
        np.testing.assert_allclose(stream[i]["root_vel"], offline["root_vel"][i], atol=1e-3)


def test_scale_tracks_only_when_upright_and_calm():
    ext = FeatureExtractor(FeatureConfig(scale_ema_alpha=0.2))
    s0 = _scale(standing_pose())
    ext.set_calibration(Calibration(torso_len=s0, hip_y=0.56))
    # Person ruhig, aber 5 % größer (näher gekommen) → Skala wird nachgeführt
    _run_stream([standing_pose(scale=1.05)] * 60, ext)
    assert ext.scale == pytest.approx(1.05 * s0, rel=0.01)
    # Ducken: Rumpf projiziert 30 % kürzer → keine Nachführung
    ext.set_calibration(Calibration(torso_len=s0, hip_y=0.56))
    crouch = standing_pose()
    crouch[[11, 12], 1] += 0.3 * (0.56 - 0.28)  # Schultern sinken
    _run_stream([crouch] * 60, ext)
    assert ext.scale == pytest.approx(s0, rel=1e-6)


def test_invalid_frame_features():
    ext = FeatureExtractor()
    lm = np.full((33, 5), np.nan, np.float32)
    m = ext.measure(lm, False, 0, SIZE)
    f = ext.features(lm, m, 0, SIZE)
    assert not f["valid"] and np.isnan(f["head_offset"]) and f["joints_norm"].shape == (23, 2)


# ------------------------------------------------------------------ Projektil: gedreht + Stoß


def _upper_body_turned() -> np.ndarray:
    """Nur der Oberkörper frontal (Schultern, Arme, Kopf), Hüfte und Beine im Profil."""
    lm = standing_pose(yaw_deg=0)
    front = standing_pose(yaw_deg=90)
    upper = list(range(0, 23))
    lm[upper] = front[upper]
    return lm


@pytest.mark.parametrize(
    ("lm", "expected"),
    [
        (standing_pose(yaw_deg=0), False),  # Profil (Blick rechts)
        (standing_pose(yaw_deg=180), False),  # Profil (Blick links)
        (standing_pose(yaw_deg=90), True),  # Brust zur Kamera
        (standing_pose(yaw_deg=270), True),  # Rücken zur Kamera
        (_upper_body_turned(), False),  # nur Oberkörper gedreht
    ],
)
def test_turned_rule(lm, expected):
    cfg = N.TurnConfig()
    assert (N.turn_votes(N.turn_metrics(lm, SIZE), cfg) >= 2) == expected
    det = N.TurnDetector(cfg)
    states = [det.update(N.turn_metrics(lm, SIZE), i / 30) for i in range(10)]
    assert states[-1] == expected
    if expected:  # Mindestdauer 0,15 s: im ersten Frame noch nicht
        assert states[0] is False


def _push_frames(side: str, toward_tv: bool, yaw: float = 90.0) -> list[dict]:
    """Gedreht stehen, dann schnelle Hand Richtung TV (Bildrichtung = feste Blickrichtung)."""
    facing = N.camera_facing(side)
    tv = facing if toward_tv else -facing
    ex = FeatureExtractor(FeatureConfig(fixed_facing=facing))
    base = standing_pose(yaw_deg=yaw)
    torso_x = 0.28 / (16 / 9)  # eine Rumpflänge in normierten Bild-x
    sh_x = (base[11, 0] + base[12, 0]) / 2
    out = []
    for i in range(30):
        lm = base.copy()
        k = min(max((i - 15) / 4, 0.0), 1.0)  # ab Frame 15 in 4 Frames (0,13 s) ausstrecken
        lm[16, 0] = sh_x + tv * k * 0.9 * torso_x
        lm[16, 1] = base[12, 1]
        m = ex.measure(lm, True, int(i * 1e9 / 30), SIZE)
        out.append(ex.features(lm, m, i, SIZE))
    return out


@pytest.mark.parametrize("side", ["left", "right"])
def test_push_toward_tv(side):
    f = _push_frames(side, toward_tv=True)
    assert f[10]["turned"] and not any(x["push"] for x in f[:15])
    assert any(x["push"] for x in f[15:])
    assert not any(x["push"] for x in _push_frames(side, toward_tv=False))  # weg vom TV
    assert not any(x["push"] for x in _push_frames(side, True, yaw=0.0))  # Profil: nie
