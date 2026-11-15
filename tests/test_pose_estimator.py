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
