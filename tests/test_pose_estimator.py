"""Integrationstest mit echtem MediaPipe-Modell auf einem Beispielbild (ohne Kamera)."""

import time

import cv2
import numpy as np
import pytest
from conftest import standing_pose

from posefighter.core.landmarks import LEFT_WRIST, NOSE, RIGHT_WRIST, is_left
from posefighter.core.pose_estimator import (
    PoseEstimator,
    PoseEstimatorConfig,
    PoseFrame,
    classify_status,
)
from posefighter.paths import PROJECT_ROOT

pytestmark = pytest.mark.skipif(
    not (PROJECT_ROOT / "models" / "pose_landmarker_lite.task").exists(),
    reason="Modelle fehlen (scripts/download_models.py)",
)


def _frame_with_person(path) -> np.ndarray:
    img = cv2.imread(str(path))
    canvas = np.full((720, 1280, 3), 90, np.uint8)
    small = cv2.resize(img, (int(img.shape[1] * 700 / img.shape[0]), 700))
    x0 = (1280 - small.shape[1]) // 2
    canvas[10:710, x0 : x0 + small.shape[1]] = small
    return canvas


def _run(est: PoseEstimator, frame: np.ndarray, n: int = 3) -> PoseFrame:
    pose = None
    for i in range(n):
        pose = est.process(frame, time.perf_counter_ns(), i)
    return pose


def test_detects_person_and_roi_maps_back(person_image):
    frame = _frame_with_person(person_image)
    with PoseEstimator(PoseEstimatorConfig(model="lite")) as est:
        full = _run(est, frame)
    with PoseEstimator(PoseEstimatorConfig(model="lite", roi_x=(0.25, 0.75))) as est:
        crop = _run(est, frame)
    assert full.valid and crop.valid
    assert full.lm_img.shape == (33, 5) and full.lm_img.dtype == np.float32
    assert full.image_size == (1280, 720)
    # Nase liegt in der Bildmitte; mit Zuschnitt auf das volle Bild zurückgerechnet
    assert abs(full.lm_img[NOSE, 0] - 0.5) < 0.1
    assert abs(crop.lm_img[NOSE, 0] - full.lm_img[NOSE, 0]) < 0.02
    assert abs(crop.lm_img[NOSE, 1] - full.lm_img[NOSE, 1]) < 0.02
    # Oberkörper-Porträt: Füße fehlen → partial
    status, missing = classify_status(full)
    assert status == "partial" and "feet" in missing


def test_empty_image_gives_invalid_pose():
    frame = np.zeros((360, 640, 3), np.uint8)
    with PoseEstimator(PoseEstimatorConfig(model="lite")) as est:
        pose = _run(est, frame)
    assert not pose.valid
    assert np.isnan(pose.lm_img).all()
    assert classify_status(pose) == ("none", [])


def test_timestamps_strictly_monotonic():
    frame = np.zeros((90, 160, 3), np.uint8)
    with PoseEstimator(PoseEstimatorConfig(model="lite")) as est:
        ts = time.perf_counter_ns()
        for i in range(3):  # gleicher Zeitstempel darf nicht zum Fehler führen
            est.process(frame, ts, i)


def test_pose_frame_dict_roundtrip():
    pose = PoseFrame(
        standing_pose(), np.zeros((33, 3), np.float32), True, 123, 7, 21.5, (1280, 720), 1
    )
    back = PoseFrame.from_dict(pose.to_dict())
    np.testing.assert_array_equal(back.lm_img, pose.lm_img)
    assert (back.ts_ns, back.frame_idx, back.image_size, back.valid) == (123, 7, (1280, 720), True)


def test_classify_status_ok_and_feet_missing():
    pose = PoseFrame(
        standing_pose(), np.zeros((33, 3), np.float32), True, 0, 0, 0.0, (1280, 720), 1
    )
    assert classify_status(pose) == ("ok", [])
    pose.lm_img[[27, 28], 1] = 1.05  # Knöchel unterhalb des Bildrands
    status, missing = classify_status(pose)
    assert status == "partial" and missing == ["feet"]


def test_classify_status_profile_with_hidden_far_side():
    pose = PoseFrame(
        standing_pose(), np.zeros((33, 3), np.float32), True, 0, 0, 0.0, (1280, 720), 1
    )
    far = [i for i in range(33) if is_left(i)]
    pose.lm_img[far, 3] = 0.1  # Profil: abgewandte Seite verdeckt → trotzdem ganz im Bild
    assert classify_status(pose) == ("ok", [])
    pose.lm_img[[LEFT_WRIST, RIGHT_WRIST], 3] = 0.1  # beide Hände unsichtbar
    assert classify_status(pose) == ("partial", ["hands"])


# ------------------------------------------------------------------ Kamera: Selbsttest/Fallback


class _FakeCap:
    """Fake-``VideoCapture``: liefert schwarze oder normale Bilder mit ~100 FPS."""

    def __init__(self, black: bool) -> None:
        self.black = black
        self.released = False

    def read(self):
        time.sleep(0.01)
        value = 0 if self.black else 120
        return True, np.full((48, 64, 3), value, np.uint8)

    def release(self) -> None:
        self.released = True


def _fake_open(black_variants: set[str], opened: list):
    from posefighter.core.camera import CameraInfo

    def open_capture(cfg):
        variant = f"{cfg.backend} {'MJPG' if cfg.mjpg else 'YUY2'} {cfg.width}x{cfg.height}"
        cap = _FakeCap(variant in black_variants)
        opened.append((variant, cap))
        info = CameraInfo(0, cfg.backend, (cfg.width, cfg.height), 30.0, (cfg.width, cfg.height),
                          30.0, "MJPG" if cfg.mjpg else "YUY2", variant)  # fmt: skip
        return cap, info

    return open_capture


def test_camera_falls_back_when_black(monkeypatch):
    from posefighter.core import camera as C

    opened: list = []
    monkeypatch.setattr(C, "open_capture", _fake_open({"dshow MJPG 1280x720"}, opened))
    cfg = C.CameraConfig(width=1280, height=720, mjpg=True, self_test_s=0.2)
    cap, info, active = C.open_with_fallback(cfg)
    assert [v for v, _ in opened] == ["dshow MJPG 1280x720", "dshow YUY2 640x360"]
    assert opened[0][1].released and not cap.released  # schwarze Variante freigegeben
    assert info.variant == "dshow YUY2 640x360" and info.test_ok and active.mjpg is False
    assert info.test_brightness > 10 and info.test_fps >= 15


def test_camera_all_black_keeps_best_and_flags(monkeypatch):
    from posefighter.core import camera as C

    opened: list = []
    black = {"dshow MJPG 1280x720", "dshow YUY2 640x360", "msmf YUY2 1280x720"}
    monkeypatch.setattr(C, "open_capture", _fake_open(black, opened))
    cap, info, _ = C.open_with_fallback(C.CameraConfig(width=1280, height=720, self_test_s=0.2))
    assert len(opened) == 3 and info.test_ok is False  # HUD: „KAMERA BELEGT?“
    assert sum(not c.released for _, c in opened) == 1 and not cap.released
