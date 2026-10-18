import numpy as np
from conftest import standing_pose

from posefighter.core.person_select import PersonSelector, PersonSelectorConfig

ASPECT = 16 / 9


def test_selects_central_larger_person():
    player = standing_pose(dx=0.02, scale=1.0)  # mittig, groß
    spectator = standing_pose(dx=-0.35, scale=0.6)  # am Rand, klein (weiter weg)
    sel = PersonSelector()
    assert sel.select(np.stack([spectator, player]), ASPECT) == 1


def test_large_person_at_border_loses_against_central():
    player = standing_pose(dx=0.0, scale=0.9)
    near_border = standing_pose(dx=0.42, scale=1.0)  # etwas größer, aber ganz am Rand
    sel = PersonSelector()
    assert sel.select(np.stack([near_border, player]), ASPECT) == 1


def test_tracking_is_stable_when_order_changes():
    sel = PersonSelector()
    player = standing_pose(dx=0.0)
    other = standing_pose(dx=-0.3, scale=0.7)
    assert sel.select(np.stack([player, other]), ASPECT) == 0
    # MediaPipe liefert die Posen in anderer Reihenfolge, Spieler bewegt sich leicht
    for step in range(1, 10):
        moved = standing_pose(dx=0.01 * step)
        assert sel.select(np.stack([other, moved]), ASPECT) == 1


def test_tracking_does_not_jump_to_other_person():
    sel = PersonSelector(PersonSelectorConfig(max_lost_frames=3))
    player = standing_pose(dx=0.0)
    other = standing_pose(dx=-0.35, scale=0.8)
    sel.select(np.stack([player]), ASPECT)
    # Spieler verschwindet, nur der Zuschauer bleibt: einige Frames lang keine Auswahl
    results = [sel.select(np.stack([other]), ASPECT) for _ in range(4)]
    assert results[:3] == [None, None, None]
    assert results[3] == 0  # nach max_lost_frames: neue Startauswahl


def test_no_poses_and_reset():
    sel = PersonSelector(PersonSelectorConfig(max_lost_frames=2))
    sel.select(np.stack([standing_pose()]), ASPECT)
    assert sel.tracking
    for _ in range(3):
        assert sel.select(np.zeros((0, 33, 5), np.float32), ASPECT) is None
    assert not sel.tracking


def test_nan_pose_is_ignored():
    sel = PersonSelector()
    bad = np.full((33, 5), np.nan, np.float32)
    assert sel.select(np.stack([bad, standing_pose()]), ASPECT) == 1
