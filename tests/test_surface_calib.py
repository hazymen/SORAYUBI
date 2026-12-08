"""平面較正の単体テスト."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.calibration.surface_calib import (
    SurfaceCalibration,
    _solve_unit_pose,
    run_finger_touch_calibration,
    run_full_calibration,
    set_scale_from_measured_distance,
    estimate_palm_width_at_touch,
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

    # 手前に浮いた指は正の距離、奥に回った指は負の距離となる
    n = calib.plane_normal_cam
    front_offset = -0.05 * n
    back_offset = 0.05 * n
    _, h_front = calib.camera_to_plane(finger_cam_real + front_offset)
    _, h_back = calib.camera_to_plane(finger_cam_real + back_offset)
    assert h_front == pytest.approx(0.05, abs=1e-3)
    assert h_back == pytest.approx(-0.05, abs=1e-3)

    # カメラ原点から指先画素への光線と平面の交点も同じ中央座標に戻る
    Kinv = np.linalg.inv(K)
    uv1 = np.array([finger_image[0], finger_image[1], 1.0], dtype=np.float32)
    ray_dir = Kinv @ uv1
    X_plane_ray, t = calib.ray_to_plane(ray_dir)
    assert X_plane_ray[0] == pytest.approx(real_scale / 2, abs=1e-2)
    assert X_plane_ray[1] == pytest.approx(real_scale / 2, abs=1e-2)
    assert t > 0


def test_unit_scale_camera_to_plane_and_ray():
    """scale=0 の単位スケールでも camera_to_plane / ray_to_plane が一貫して動作する."""
    K, corners_image, finger_image, _, _, _, finger_cam_real = _make_synthetic_scene()

    unit_obj = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(unit_obj, corners_image, K, None, flags=cv2.SOLVEPNP_IPPE)
    calib = SurfaceCalibration(K=K, rvec=rvec, tvec=tvec, scale=0.0, corners_image=corners_image)
    assert not calib.is_ready
    assert calib.plane_distance_cam > 0

    # scale=0 でもカメラ座標の点を平面座標に変換でき、距離の符号が正しくつく
    _, h = calib.camera_to_plane(finger_cam_real)
    assert h > 0  # 単位平面は実平面より遠いため、指先は単位平面の手前側（正）

    # カメラ原点から指先画素への光線と単位平面の交点は中央 (0.5, 0.5)
    Kinv = np.linalg.inv(K)
    uv1 = np.array([finger_image[0], finger_image[1], 1.0], dtype=np.float32)
    ray_dir = Kinv @ uv1
    X_plane_ray, t = calib.ray_to_plane(ray_dir)
    assert X_plane_ray[0] == pytest.approx(0.5, abs=1e-2)
    assert X_plane_ray[1] == pytest.approx(0.5, abs=1e-2)
    assert t > 0


def test_set_scale_from_measured_distance():
    """実測距離からスケールを直接設定できる."""
    K, corners_image, finger_image, finger_depth, real_scale, tvec_true, finger_cam_real = _make_synthetic_scene()

    unit_obj = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(unit_obj, corners_image, K, None, flags=cv2.SOLVEPNP_IPPE)
    calib = SurfaceCalibration(K=K, rvec=rvec, tvec=tvec, scale=0.0, corners_image=corners_image)

    measured_distance = float(np.linalg.norm(tvec_true))
    calib = set_scale_from_measured_distance(calib, measured_distance)
    assert calib.is_ready
    assert calib.scale == pytest.approx(real_scale, rel=0.05)
    assert calib.plane_distance_cam == pytest.approx(measured_distance, rel=0.05)


def test_estimate_palm_width_at_touch():
    """指タッチ時の画素情報から手の実幅を推定できる."""
    K, corners_image, finger_image, finger_depth, real_scale, tvec_true, finger_cam_real = _make_synthetic_scene()

    unit_obj = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(unit_obj, corners_image, K, None, flags=cv2.SOLVEPNP_IPPE)
    calib = SurfaceCalibration(K=K, rvec=rvec, tvec=tvec, scale=0.0, corners_image=corners_image)
    calib = run_finger_touch_calibration(calib, (finger_image[0], finger_image[1]), finger_depth)

    # 合成データでは l_px = focal * palm_width / actual_depth
    # この関係を逆算して palm_width が元に戻るか確認
    focal = (K[0, 0] + K[1, 1]) / 2.0
    actual_depth = float(np.linalg.norm(finger_cam_real))
    palm_width_true = 0.085
    l_px = focal * palm_width_true / actual_depth

    estimated_pw = estimate_palm_width_at_touch(
        calib, (finger_image[0], finger_image[1]), l_px
    )
    assert estimated_pw == pytest.approx(palm_width_true, rel=0.05)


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


def test_unit_pose_selection_prefers_fronto_parallel():
    """正面平行に近い四角形では反転解(傾いた解)ではなく正面平行解を選ぶ.

    IPPE は正面平行に近い四角形で誤差ほぼ同等の2解を返し、
    OpenCV が傾いた反転解を返すことがある(rvec ~ ±1 rad)。
    """
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32)
    # 正面平行の単位正方形を距離2.0mに配置して投影
    true_distance = 2.0
    unit_obj = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    rvec_true = np.zeros(3, dtype=np.float32)
    tvec_true = np.array([-0.4, -0.3, true_distance], dtype=np.float32)
    proj, _ = cv2.projectPoints(unit_obj, rvec_true, tvec_true, K, None)
    corners_image = proj.reshape(-1, 2).astype(np.float32)

    rvec, tvec = _solve_unit_pose(corners_image, K)
    assert float(np.linalg.norm(rvec)) < 0.3  # 反転解(±1 rad)ではなく正面平行に近い
    n = (cv2.Rodrigues(rvec)[0])[:, 2]
    assert float(np.dot(n, tvec)) == pytest.approx(true_distance, abs=0.05)


def test_palm_width_est_roundtrip():
    """推定 palm_width を較正ファイルに保存・復元できる."""
    K, corners_image, finger_image, finger_depth, _, _, _ = _make_synthetic_scene()
    unit_obj = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(unit_obj, corners_image, K, None, flags=cv2.SOLVEPNP_IPPE)
    calib = SurfaceCalibration(K=K, rvec=rvec, tvec=tvec, scale=0.0, corners_image=corners_image)
    calib = run_finger_touch_calibration(calib, (finger_image[0], finger_image[1]), finger_depth)
    calib.palm_width_m_est = 0.0823

    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    calib.save(path)
    calib2 = SurfaceCalibration.load(path)
    import os
    os.remove(path)
    assert calib2.palm_width_m_est == pytest.approx(0.0823, abs=1e-6)


def test_old_format_without_palm_width_est():
    """palm_width_m_est キーが無い旧形式ファイルは 0 として読める."""
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32)
    corners = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.float32)
    old = {
        "K": K.tolist(),
        "rvec": [0.0, 0.0, 0.0],
        "tvec": [-0.4, -0.3, 2.0],
        "scale": 0.5,
        "corners_image": corners.tolist(),
        "l_px_at_touch": 100.0,
    }
    calib = SurfaceCalibration.from_dict(old)
    assert calib.palm_width_m_est == 0.0
    assert calib.is_ready
