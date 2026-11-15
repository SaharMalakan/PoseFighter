import numpy as np
from conftest import standing_pose

from posefighter.core import landmarks as L


def test_names_and_indices():
    assert len(L.NAMES) == L.NUM_LANDMARKS == 33
    assert L.INDEX["right_wrist"] == L.RIGHT_WRIST == 16
    assert L.INDEX["left_hip"] == L.LEFT_HIP == 23
    assert len(L.BODY) == 23 and 1 not in L.BODY and 10 not in L.BODY


def test_left_right_pairs_consistent():
    seen = set()
    for a, b in L.LEFT_RIGHT_PAIRS:
        assert L.is_left(a) and L.is_right(b), (a, b)
        assert L.NAMES[a].replace("left", "") == L.NAMES[b].replace("right", "")
        assert a not in seen and b not in seen
        seen |= {a, b}
    # alle seitlichen Landmarks sind gepaart
    sided = {i for i in range(33) if L.is_left(i) or L.is_right(i)}
    assert sided == seen


def test_mirror_twice_is_identity(stand):
    seq = np.stack([stand, stand * 0.9 + 0.01])
    once = L.mirror_landmarks(seq)
    assert not np.allclose(once, seq)
    np.testing.assert_allclose(L.mirror_landmarks(once), seq, atol=1e-6)


def test_mirror_swaps_sides(stand):
    m = L.mirror_landmarks(stand)
    # rechte Hand des Originals (kleines x) wird zur linken Hand, gespiegelt bei 1 - x
    assert np.isclose(m[L.LEFT_WRIST, 0], 1 - stand[L.RIGHT_WRIST, 0])
    assert np.isclose(m[L.LEFT_WRIST, 1], stand[L.RIGHT_WRIST, 1])


def test_centered_mirror():
    xy = np.random.default_rng(0).normal(size=(33, 2))
    m = L.mirror_landmarks(xy, normalized=False)
    np.testing.assert_allclose(m[L.LEFT_WRIST, 0], -xy[L.RIGHT_WRIST, 0])


def test_mid_points_vectorized(stand):
    seq = np.stack([stand, stand])
    np.testing.assert_allclose(L.hip_mid(seq)[0], [0.5, 0.56], atol=1e-6)
    assert L.shoulder_mid(seq).shape == (2, 2)


def test_head_center_weighted_by_visibility():
    lm = standing_pose(yaw_deg=90)  # frontal: die Ohren liegen links und rechts der Kopfmitte
    c = L.head_center(lm)
    np.testing.assert_allclose(c, [0.5, 0.18], atol=1e-6)
    lm[L.LEFT_EAR, 3] = 0.0  # linkes Ohr verdeckt → Mitte wandert Richtung rechtes Ohr
    c2 = L.head_center(lm)
    assert c2[0] < c[0]


def test_pair_visibility_takes_better_side(stand):
    lm = stand.copy()
    lm[L.LEFT_WRIST, 3], lm[L.RIGHT_WRIST, 3] = 0.1, 0.8  # Profil: eine Hand verdeckt
    lm[L.RIGHT_ANKLE, 3] = np.nan
    vis = L.pair_visibility(lm, [(L.LEFT_WRIST, L.RIGHT_WRIST), (L.LEFT_ANKLE, L.RIGHT_ANKLE)])
    np.testing.assert_allclose(vis, [0.8, 0.95], atol=1e-6)


def test_head_center_all_invisible_is_nan(stand):
    lm = stand.copy()
    lm[list(L.HEAD), 3] = 0.0
    assert np.isnan(L.head_center(lm)).all()
    lm = stand.copy()
    lm[list(L.HEAD), :2] = np.nan
    assert np.isnan(L.head_center(lm)).all()
