"""平面較正の単体テスト."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.calibration.surface_calib import (
    SurfaceCalibration,
    run_finger_touch_calibration,
)


def _make_synthetic_scene():
    """合成データで単位スケールPnP + 指タッチ較正をテスト."""
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32)
    # 実際の平面: 0.5m x 0.5m, カメラから1.0m
    real_scale = 0.5
    rvec_true = np.array([0.1, -0.15, 0.05], dtype=np.float32)
    tvec_true = np.array([-0.1, 0.05, 1.0], dtype=np.float32)  # 距離約1.02m
    R_true = cv2.Rodrigues(rvec_true)[0]

    obj_real = np.array([
        [0, 0, 0], [real_scale, 0, 0], [real_scale, real_scale, 0], [0, real_scale, 0]
    ], dtype=np.float32)
    proj, _ = cv2.projectPoints(obj_real, rvec_true, tvec_true, K, None)
    corners_image = proj.reshape(-1, 2).astype(np.float32)

    # 指先: 平面中央を指す (real_scale/2, real_scale/2, 0)
    finger_obj = np.array([[real_scale / 2, real_scale / 2, 0]], dtype=np.float32)
    finger_proj, _ = cv2.projectPoints(finger_obj, rvec_true, tvec_true, K, None)
    finger_image = finger_proj.reshape(2).astype(np.float32)
    finger_cam = ((R_true @ finger_obj.T).T + tvec_true).reshape(3)
    finger_depth = float(finger_cam[2])  # Z座標を深度として使用

    return K, corners_image, finger_image, finger_depth, real_scale, tvec_true, finger_cam


def test_unit_pnp_and_scale_calibration():
    K, corners_image, finger_image, finger_depth, real_scale, tvec_true, _ = _make_synthetic_scene()

    unit_obj = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(unit_obj, corners_image, K, None, flags=cv2.SOLVEPNP_IPPE)
    assert ok

    calib = SurfaceCalibration(K=K, rvec=rvec, tvec=tvec, scale=0.0, corners_image=corners_image)
    assert not calib.is_ready

    calib = run_finger_touch_calibration(calib, (finger_image[0], finger_image[1]), finger_depth)
    assert calib.is_ready
    assert calib.scale == pytest.approx(real_scale, rel=0.05)
    assert calib.plane_distance_cam == pytest.approx(float(np.linalg.norm(tvec_true)), rel=0.05)


def test_image_to_plane_and_camera_to_plane():
    K, corners_image, finger_image, finger_depth, real_scale, _, finger_cam_real = _make_synthetic_scene()

    unit_obj = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(unit_obj, corners_image, K, None, flags=cv2.SOLVEPNP_IPPE)
    calib = SurfaceCalibration(K=K, rvec=rvec, tvec=tvec, scale=0.0, corners_image=corners_image)
    calib = run_finger_touch_calibration(calib, (finger_image[0], finger_image[1]), finger_depth)

    # 4隅の画像点は平面の4隅(メートル)に戻る
    plane_pts = calib.image_to_plane(corners_image)
    expected = np.array([[0, 0], [real_scale, 0], [real_scale, real_scale], [0, real_scale]], dtype=np.float32)
    assert np.linalg.norm(plane_pts - expected) < 1e-2

    # 指先3D点（合成データで作成）を平面座標に変換
    X_plane, h = calib.camera_to_plane(finger_cam_real)
    assert X_plane[0] == pytest.approx(real_scale / 2, abs=1e-2)
    assert X_plane[1] == pytest.approx(real_scale / 2, abs=1e-2)
    assert h == pytest.approx(0.0, abs=1e-2)


def test_save_load():
    K, corners_image, finger_image, finger_depth, _, _, _ = _make_synthetic_scene()
    unit_obj = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(unit_obj, corners_image, K, None, flags=cv2.SOLVEPNP_IPPE)
    calib = SurfaceCalibration(K=K, rvec=rvec, tvec=tvec, scale=0.0, corners_image=corners_image)
    calib = run_finger_touch_calibration(calib, (finger_image[0], finger_image[1]), finger_depth)

    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    calib.save(path)
    calib2 = SurfaceCalibration.load(path)
    assert calib2.is_ready
    np.testing.assert_array_almost_equal(calib.K, calib2.K)
    np.testing.assert_array_almost_equal(calib.corners_image, calib2.corners_image)
    assert calib2.scale == pytest.approx(calib.scale, rel=1e-6)
    import os
    os.remove(path)
