import json

import numpy as np
import pytest
from conftest import standing_pose

from posefighter.core.clip_io import (
    SCHEMA_VERSION,
    Clip,
    check_quality,
    clip_path,
    load_clip,
    load_meta,
    make_clip_id,
    quality,
    save_clip,
)
from posefighter.core.landmarks import is_left


def _clip(n=30, feet_vis=0.95) -> Clip:
    lm = np.stack([standing_pose(dx=0.001 * i) for i in range(n)])
    lm[:, [27, 28, 29, 30, 31, 32], 3] = feet_vis
    return Clip(
        lm_img=lm,
        lm_world=np.random.default_rng(0).normal(size=(n, 33, 3)).astype(np.float32),
        t_ms=np.arange(n) * 33.3,
        valid=np.ones(n, bool),
        meta={
            "clip_id": "P01_x_0000_punch_left",
            "label": "punch",
            "variant": "left",
            "notes": "Größe ä",
        },
    )


def test_roundtrip_equal(tmp_path):
    clip = _clip()
    path = tmp_path / "a" / "clip.npz"
    save_clip(path, clip)
    back = load_clip(path)
    np.testing.assert_array_equal(back.lm_img, clip.lm_img)
    np.testing.assert_array_equal(back.lm_world, clip.lm_world)
    np.testing.assert_array_equal(back.t_ms, clip.t_ms)
    np.testing.assert_array_equal(back.valid, clip.valid)
    assert back.meta["label"] == "punch" and back.meta["notes"] == "Größe ä"
    assert back.meta["schema_version"] == SCHEMA_VERSION
    assert back.lm_img.dtype == np.float32 and back.t_ms.dtype == np.float64
    assert load_meta(path)["clip_id"] == clip.meta["clip_id"]
    assert not list(tmp_path.rglob("*.tmp"))  # atomar geschrieben


def test_loads_without_pickle(tmp_path):
    path = tmp_path / "clip.npz"
    save_clip(path, _clip())
    with np.load(path, allow_pickle=False) as npz:
        assert set(npz.files) == {"lm_img", "lm_world", "t_ms", "valid", "meta"}
        assert json.loads(str(npz["meta"]))["variant"] == "left"


def test_schema_version_checked(tmp_path):
    path = tmp_path / "old.npz"
    clip = _clip(5)
    np.savez(
        path,
        lm_img=clip.lm_img,
        lm_world=clip.lm_world,
        t_ms=clip.t_ms,
        valid=clip.valid,
        meta=np.array(json.dumps({"schema_version": 99})),
    )
    with pytest.raises(ValueError, match="schema_version"):
        load_clip(path)


def test_quality_and_reasons():
    q = quality(_clip())
    assert q["valid_ratio"] == 1.0 and q["max_gap_ms"] == pytest.approx(33.3)
    assert check_quality(q) == (True, "")
    q_feet = quality(_clip(feet_vis=0.0))
    ok, reason = check_quality(q_feet, min_key_visibility=0.8)
    assert not ok and reason == "Füße nicht im Bild"
    profile = _clip()
    profile.lm_img[:, [i for i in range(33) if is_left(i)], 3] = 0.1  # abgewandte Seite verdeckt
    assert check_quality(quality(profile)) == (True, "")
    clip = _clip()
    clip.valid[:10] = False
    assert "nicht erkannt" in check_quality(quality(clip))[1]
    clip = _clip()
    clip.t_ms[15:] += 500
    assert "Bildaussetzer" in check_quality(quality(clip))[1]


def test_names(tmp_path):
    assert make_clip_id("P01", "20261019-101500_basis", 7, "lean", "forward_tap") == (
        "P01_20261019-101500_basis_0007_lean_forward_tap"
    )
    assert make_clip_id("P01", "s", 0, "jump") == "P01_s_0000_jump"
    assert clip_path(tmp_path, "P01", "s", "c") == tmp_path / "P01" / "s" / "c.npz"


def test_quality_accepts_turned_projectile_clip():
    """Gedrehte Clips (Projektil) dürfen nicht wegen „nicht seitlich“ abgelehnt werden."""
    for yaw in (90, 270):
        lm = np.stack([standing_pose(yaw_deg=yaw)] * 30)
        clip = Clip(lm, np.zeros((30, 33, 3), np.float32), np.arange(30) * 33.3,
                    np.ones(30, bool), {})  # fmt: skip
        ok, reason = check_quality(quality(clip))
        assert ok, reason
