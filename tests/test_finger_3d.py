"""指先3D推定の単体テスト."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.calibration.surface_calib import SurfaceCalibration, run_finger_touch_calibration
from src.tracking.finger_3d import Finger3DEstimator


def _make_scene():
    """合成データ: 0.5m x 0.5m の平面を 1.0m 前方に配置."""
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32)
    real_scale = 0.5
    rvec_true = np.array([0.1, -0.15, 0.05], dtype=np.float32)
    tvec_true = np.array([-0.1, 0.05, 1.0], dtype=np.float32)
    R_true = cv2.Rodrigues(rvec_true)[0]

    obj_real = np.array([
        [0, 0, 0], [real_scale, 0, 0], [real_scale, real_scale, 0], [0, real_scale, 0]
    ], dtype=np.float32)
    proj, _ = cv2.projectPoints(obj_real, rvec_true, tvec_true, K, None)
    corners_image = proj.reshape(-1, 2).astype(np.float32)

    # 指先: 平面中央を指す
    finger_obj = np.array([[real_scale / 2, real_scale / 2, 0]], dtype=np.float32)
    finger_proj, _ = cv2.projectPoints(finger_obj, rvec_true, tvec_true, K, None)
    finger_image = finger_proj.reshape(2).astype(np.float32)
    finger_cam = ((R_true @ finger_obj.T).T + tvec_true).reshape(3)
    finger_depth = float(finger_cam[2])

    unit_obj = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(unit_obj, corners_image, K, None, flags=cv2.SOLVEPNP_IPPE)
    assert ok
    calib = SurfaceCalibration(K=K, rvec=rvec, tvec=tvec, scale=0.0, corners_image=corners_image)
    calib = run_finger_touch_calibration(calib, (finger_image[0], finger_image[1]), finger_depth)

    return calib, finger_image, finger_cam, real_scale, K


def test_cursor_at_center():
    """平面中央を指した画素ならカーソルも中央になる."""
    calib, finger_image, _, real_scale, _ = _make_scene()
    estimator = Finger3DEstimator(calib, palm_width_m=0.085)

    # 深度手がかりとして手幅5-17を含むランドマークを作成
    # 画像上で 8.5cm が 68px になるよう配置 -> z ≈ 800 * 0.085 / 68 = 1.0m
    w_px = 68.0
    cx, cy = finger_image
    landmarks = {
        5: ((cx - w_px / 2) / 640, (cy) / 480, 0.0),
        17: ((cx + w_px / 2) / 640, (cy) / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }

    est = estimator.estimate(landmarks, 640, 480)
    assert est is not None
    nx, ny = est["cursor_norm"]
    assert nx == pytest.approx(0.5, abs=0.05)
    assert ny == pytest.approx(0.5, abs=0.05)
    # 深度推定の誤差により平面上から少しずれるが、カーソル位置は安定
    assert abs(est["distance_plane_m"]) < 0.10


def test_cursor_ray_independent_of_depth():
    """カーソルは指先画素（光線方向）のみに依存し、深度推定誤差の影響を受けにくい."""
    calib, finger_image, _, real_scale, _ = _make_scene()
    estimator = Finger3DEstimator(calib, palm_width_m=0.085)

    cx, cy = finger_image
    w_px = 68.0
    landmarks = {
        5: ((cx - w_px / 2) / 640, cy / 480, 0.0),
        17: ((cx + w_px / 2) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }
    est1 = estimator.estimate(landmarks, 640, 480)

    # 手幅を 10% 広く見積もると深度が 10% 浅くなるが、カーソル位置は変わらない
    landmarks_wide = {
        5: ((cx - w_px * 1.1 / 2) / 640, cy / 480, 0.0),
        17: ((cx + w_px * 1.1 / 2) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }
    est2 = estimator.estimate(landmarks_wide, 640, 480)

    assert est1 is not None
    assert est2 is not None
    assert est1["depth_m"] != pytest.approx(est2["depth_m"], abs=0.01)
    assert est1["cursor_norm"][0] == pytest.approx(est2["cursor_norm"][0], abs=1e-3)
    assert est1["cursor_norm"][1] == pytest.approx(est2["cursor_norm"][1], abs=1e-3)


def test_width_smoothing_reduces_noise():
    """width_alpha < 1.0 で手幅推定が平滑化され、深度が安定する."""
    calib, finger_image, _, _, _ = _make_scene()
    estimator = Finger3DEstimator(calib, palm_width_m=0.085, width_alpha=0.3)

    cx, cy = finger_image
    base_w = 68.0
    depths = []
    for i in range(30):
        # 手幅にノイズを加える
        noise = np.random.normal(0.0, 3.0)
        w = base_w + noise
        landmarks = {
            5: ((cx - w / 2) / 640, cy / 480, 0.0),
            17: ((cx + w / 2) / 640, cy / 480, 0.0),
            8: (cx / 640, cy / 480, 0.0),
        }
        est = estimator.estimate(landmarks, 640, 480)
        assert est is not None
        depths.append(est["depth_m"])

    depth_std = float(np.std(depths[10:]))  # 初期の遷移を除く
    assert depth_std < 0.05  # 5cm未満の標準偏差


def test_median_filter_rejects_outliers():
    """median フィルタで外れ値（一時的な手幅の急変）を除去できる."""
    calib, finger_image, _, _, _ = _make_scene()
    estimator = Finger3DEstimator(
        calib,
        palm_width_m=0.085,
        width_filter="median",
        width_window=5,
        width_outlier_ratio=0.20,
    )

    cx, cy = finger_image
    base_w = 68.0
    depths = []
    for i in range(20):
        # 通常ノイズ
        w = base_w + np.random.normal(0.0, 2.0)
        landmarks = {
            5: ((cx - w / 2) / 640, cy / 480, 0.0),
            17: ((cx + w / 2) / 640, cy / 480, 0.0),
            8: (cx / 640, cy / 480, 0.0),
        }
        est = estimator.estimate(landmarks, 640, 480)
        assert est is not None
        depths.append(est["depth_m"])

    # 外れ値フレーム: 手幅を 50% 増やす（極端に近く見える）
    outlier_w = base_w * 1.5
    landmarks = {
        5: ((cx - outlier_w / 2) / 640, cy / 480, 0.0),
        17: ((cx + outlier_w / 2) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }
    est_outlier = estimator.estimate(landmarks, 640, 480)
    assert est_outlier is not None

    # 外れ値フレームの深度は通常深度に近い値に抑制される
    normal_depth = float(np.mean(depths[-5:]))
    outlier_depth = est_outlier["depth_m"]
    assert abs(outlier_depth - normal_depth) < 0.10  # 10cm 未満の変動に抑制


def test_ratio_based_distance_after_touch():
    """タッチ時の手幅を記録後、比率ベースで距離を推定できる."""
    calib, finger_image, _, _, _ = _make_scene()
    # タッチ時の手幅を記録
    calib.l_px_at_touch = 68.0

    estimator = Finger3DEstimator(calib, palm_width_m=0.085)

    cx, cy = finger_image
    # タッチ時と同じ手幅 -> 距離 0
    touch_landmarks = {
        5: ((cx - 68.0 / 2) / 640, cy / 480, 0.0),
        17: ((cx + 68.0 / 2) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }
    est = estimator.estimate(touch_landmarks, 640, 480)
    assert est is not None
    assert est["distance_plane_m"] == pytest.approx(0.0, abs=0.03)

    # 手幅を 10% 大きく -> 手前に 10% 近づいたことになる
    hover_landmarks = {
        5: ((cx - 68.0 * 1.1 / 2) / 640, cy / 480, 0.0),
        17: ((cx + 68.0 * 1.1 / 2) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }
    est = estimator.estimate(hover_landmarks, 640, 480)
    assert est is not None
    # 平面距離の 10% 程度手前
    expected_dist = calib.plane_distance_cam * (1.0 - 1.0 / 1.1)
    assert est["distance_plane_m"] == pytest.approx(expected_dist, rel=0.05)


def test_distance_plane_sign():
    """指が手前にあれば distance_plane_m は正、平面上なら 0."""
    calib, finger_image, _, _, _ = _make_scene()
    estimator = Finger3DEstimator(calib, palm_width_m=0.085)

    cx, cy = finger_image
    w_px = 68.0
    base = {
        5: ((cx - w_px / 2) / 640, cy / 480, 0.0),
        17: ((cx + w_px / 2) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }

    # 手幅を大きく見積もると深度が浅くなり、指が平面上より手前にあると判定される
    wide = dict(base)
    wide[5] = ((cx - w_px * 1.2 / 2) / 640, cy / 480, 0.0)
    wide[17] = ((cx + w_px * 1.2 / 2) / 640, cy / 480, 0.0)
    est = estimator.estimate(wide, 640, 480)
    assert est is not None
    assert est["distance_plane_m"] > 0.01


def test_depth_clamped_to_range():
    """絶対深度が妥当範囲にクランプされ、異常値(数十m等)が表示されない."""
    calib, finger_image, _, _, _ = _make_scene()
    estimator = Finger3DEstimator(calib, palm_width_m=0.085, depth_min_m=0.05, depth_max_m=3.0)

    cx, cy = finger_image
    # 手幅 l_px=12px (画像幅640の1.9%: 拒否閾値0.012より大きい)
    # -> 生の深度 z = 800 * 0.085 / 12 = 5.67m は上限 3.0m にクランプされる
    landmarks = {
        5: ((cx - 6.0) / 640, cy / 480, 0.0),
        17: ((cx + 6.0) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }
    est = estimator.estimate(landmarks, 640, 480)
    assert est is not None
    assert est["depth_m"] == pytest.approx(3.0, abs=0.01)

    # 逆に極端に近い(手幅が巨大)場合は下限にクランプされる
    # (l_px=600px では生の深度 z = 800*0.085/600 = 0.113m)
    estimator_near = Finger3DEstimator(calib, palm_width_m=0.085, depth_min_m=0.2, depth_max_m=3.0)
    landmarks_near = {
        5: ((cx - 600.0 / 2) / 640, cy / 480, 0.0),
        17: ((cx + 600.0 / 2) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }
    est_near = estimator_near.estimate(landmarks_near, 640, 480)
    assert est_near is not None
    assert est_near["depth_m"] == pytest.approx(0.2, abs=0.01)


def test_degenerate_width_rejected():
    """手幅が画像幅に対して潰れすぎている場合は推定自体を拒否する."""
    calib, finger_image, _, _, _ = _make_scene()
    estimator = Finger3DEstimator(calib, palm_width_m=0.085, min_width_ratio=0.012)

    cx, cy = finger_image
    # l_px = 6px (640の0.94% < 1.2%) -> 測定不能として None
    landmarks = {
        5: ((cx - 3.0) / 640, cy / 480, 0.0),
        17: ((cx + 3.0) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }
    assert estimator.estimate(landmarks, 640, 480) is None


def test_median_filter_tracks_sustained_change():
    """手幅の持続的な変化(急な手の接近)でもフィルタが追従し深度が更新される.

    旧実装は偏差超過時に中央値を履歴に戻していたため、急な移動後に
    手幅フィルタが永久に固定され d_cam が古い距離のまま凍結する不具合があった。
    """
    calib, finger_image, _, _, _ = _make_scene()
    estimator = Finger3DEstimator(
        calib,
        palm_width_m=0.085,
        width_filter="median",
        width_window=7,
        width_outlier_ratio=0.20,
    )

    cx, cy = finger_image

    def make_landmarks(w_px):
        return {
            5: ((cx - w_px / 2) / 640, cy / 480, 0.0),
            17: ((cx + w_px / 2) / 640, cy / 480, 0.0),
            8: (cx / 640, cy / 480, 0.0),
        }

    # 初期状態: 手幅68px -> z = 800*0.085/68 = 1.0m
    est = estimator.estimate(make_landmarks(68.0), 640, 480)
    assert est is not None
    assert est["depth_m"] == pytest.approx(1.0, abs=0.05)

    # 手を一気に近づける: 生手幅 150px (真の z = 800*0.085/150 = 0.453m)
    # 旧実装では外れ値除去が永久に中央値に固定し深度は1.0mのまま
    for _ in range(60):
        est = estimator.estimate(make_landmarks(150.0), 640, 480)
        assert est is not None

    assert est["depth_m"] == pytest.approx(0.453, rel=0.10)
    # フィルタ後の手幅も生値に追従している
    assert est["l_px_filtered"] == pytest.approx(150.0, rel=0.10)


def test_median_filter_still_rejects_single_outlier():
    """単一帧の外れ値は従来どおり抑制される（追従制限でもグリッチは暴発しない）."""
    calib, finger_image, _, _, _ = _make_scene()
    estimator = Finger3DEstimator(
        calib,
        palm_width_m=0.085,
        width_filter="median",
        width_window=7,
        width_outlier_ratio=0.20,
    )

    cx, cy = finger_image
    depths = []
    for _ in range(20):
        landmarks = {
            5: ((cx - 68.0 / 2) / 640, cy / 480, 0.0),
            17: ((cx + 68.0 / 2) / 640, cy / 480, 0.0),
            8: (cx / 640, cy / 480, 0.0),
        }
        est = estimator.estimate(landmarks, 640, 480)
        assert est is not None
        depths.append(est["depth_m"])

    # 外れ値フレーム: 手幅を 50% 増やす（極端に近く見える）
    landmarks = {
        5: ((cx - 68.0 * 1.5 / 2) / 640, cy / 480, 0.0),
        17: ((cx + 68.0 * 1.5 / 2) / 640, cy / 480, 0.0),
        8: (cx / 640, cy / 480, 0.0),
    }
    est_outlier = estimator.estimate(landmarks, 640, 480)
    assert est_outlier is not None

    normal_depth = float(np.mean(depths[-5:]))
    assert abs(est_outlier["depth_m"] - normal_depth) < 0.10
