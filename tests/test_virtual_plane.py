"""仮想平面(空中平面)の単体テスト."""
from __future__ import annotations

import numpy as np
import pytest

from src.calibration.surface_calib import build_virtual_plane_calibration
from src.calibration.virtual_plane import load_saved_distance_cm, save_distance_cm
from src.tracking.finger_3d import Finger3DEstimator


def _make_K() -> np.ndarray:
    return np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32)


def test_virtual_plane_geometry():
    """指定距離・FOV一杯のサイズで仮想平面が構築される."""
    K = _make_K()
    w, h, distance = 640, 480, 1.0
    calib = build_virtual_plane_calibration(K, w, h, distance)

    assert calib.is_ready
    assert calib.l_px_at_touch == 0.0  # 絶対深度モード(手幅仮定)で動作する
    assert calib.plane_distance_cam == pytest.approx(distance, rel=1e-3)
    # FOV一杯: 幅 = w*d/fx, 高さ = h*d/fy
    assert calib.plane_width_m == pytest.approx(w * distance / K[0, 0], rel=1e-2)
    assert calib.plane_height_m == pytest.approx(h * distance / K[1, 1], rel=1e-2)
    # 法線はカメラ光軸方向
    assert calib.plane_normal_cam[2] == pytest.approx(1.0, abs=1e-3)


def test_virtual_plane_ray_intersections():
    """画像中心の光線は平面中心、四隅の光線は平面の四隅に当たる."""
    K = _make_K()
    w, h, distance = 640, 480, 0.8
    calib = build_virtual_plane_calibration(K, w, h, distance)
    Kinv = np.linalg.inv(K)

    # 画像中心 -> 平面中心
    ray_center = Kinv @ np.array([w / 2, h / 2, 1.0], dtype=np.float32)
    xy, t = calib.ray_to_plane(ray_center)
    assert xy[0] == pytest.approx(calib.plane_width_m / 2, abs=1e-2)
    assert xy[1] == pytest.approx(calib.plane_height_m / 2, abs=1e-2)
    assert t > 0

    # 画像四隅 -> 正規化座標の四隅
    for uv, (ex, ey) in [
        ((0, 0), (0.0, 0.0)),
        ((w, 0), (1.0, 0.0)),
        ((w, h), (1.0, 1.0)),
        ((0, h), (0.0, 1.0)),
    ]:
        ray = Kinv @ np.array([uv[0], uv[1], 1.0], dtype=np.float32)
        xy, _ = calib.ray_to_plane(ray)
        nx = xy[0] / calib.plane_width_m
        ny = xy[1] / calib.plane_height_m
        assert nx == pytest.approx(ex, abs=1e-2)
        assert ny == pytest.approx(ey, abs=1e-2)


def test_virtual_plane_signed_distance():
    """平面前方の点は正の符号付き距離、平面の位置は距離0."""
    K = _make_K()
    distance = 0.6
    calib = build_virtual_plane_calibration(K, 640, 480, distance)

    # 平面上の点(光軸上, 距離d): 符号付き距離0
    _, h_on = calib.camera_to_plane(np.array([0.0, 0.0, distance], dtype=np.float32))
    assert h_on == pytest.approx(0.0, abs=1e-4)

    # 手前(奥)の点: 正(負)
    _, h_front = calib.camera_to_plane(np.array([0.0, 0.0, distance - 0.05], dtype=np.float32))
    _, h_back = calib.camera_to_plane(np.array([0.0, 0.0, distance + 0.05], dtype=np.float32))
    assert h_front == pytest.approx(0.05, abs=1e-3)
    assert h_back == pytest.approx(-0.05, abs=1e-3)


def test_finger_3d_absolute_depth_mode_with_virtual_plane():
    """仮想平面では l_px_at_touch=0 のため絶対深度モードで距離③が算出される."""
    K = _make_K()
    distance = 1.0
    calib = build_virtual_plane_calibration(K, 640, 480, distance)

    estimator = Finger3DEstimator(calib, palm_width_m=0.085)
    # 指先は画像中央、手幅 l_px=100px -> z = focal * palm / l_px = 800*0.085/100 = 0.68m
    landmarks = {
        8: (0.5, 0.5),                    # 人差し指TIP
        5: (0.5 - 50 / 640, 0.5),         # 人差し指MCP
        17: (0.5 + 50 / 640, 0.5),        # 小指MCP
    }
    est = estimator.estimate(landmarks, 640, 480)
    assert est is not None
    # カーソルは深度に依存せず平面中心
    assert est["cursor_norm"][0] == pytest.approx(0.5, abs=1e-2)
    assert est["cursor_norm"][1] == pytest.approx(0.5, abs=1e-2)
    # 絶対深度モード: 距離③ = 平面距離 - 指先深度
    expected_z = 800.0 * 0.085 / 100.0
    assert est["distance_plane_m"] == pytest.approx(distance - expected_z, abs=0.02)
    assert est["depth_m"] == pytest.approx(expected_z, abs=0.02)


def test_distance_state_roundtrip(tmp_path):
    """調整済み距離の保存・読込と不正ファイル時のフォールバック."""
    path = tmp_path / "virtual_plane.json"

    # 未保存時はデフォルト
    assert load_saved_distance_cm(path, 60.0) == 60.0

    save_distance_cm(path, 42.5)
    assert load_saved_distance_cm(path, 60.0) == 42.5

    # 破損ファイルはデフォルトにフォールバック
    path.write_text("not json", encoding="utf-8")
    assert load_saved_distance_cm(path, 60.0) == 60.0

    # 負値・ゼロも不正として扱う
    save_distance_cm(path, 30.0)
    path.write_text('{"distance_cm": -5}', encoding="utf-8")
    assert load_saved_distance_cm(path, 60.0) == 60.0

    with pytest.raises(ValueError):
        save_distance_cm(path, 0.0)


def test_touch_reference_roundtrip(tmp_path):
    """Zキー仮想平面較正のタッチ参照の保存・読込・保持・削除."""
    from src.calibration.virtual_plane import clear_touch_reference, load_touch_reference

    path = tmp_path / "virtual_plane.json"

    # 未保存時は None
    assert load_touch_reference(path) is None

    # タッチ参照付きで保存
    save_distance_cm(path, 42.5, touch=(42.5, 95.0))
    assert load_saved_distance_cm(path, 60.0) == 42.5
    assert load_touch_reference(path) == (42.5, 95.0)

    # touch 指定なしの上書き(Up/Down調整)でも既存の参照は保持される
    save_distance_cm(path, 50.0)
    assert load_saved_distance_cm(path, 60.0) == 50.0
    assert load_touch_reference(path) == (42.5, 95.0)

    # 削除(カメラ切替時)
    clear_touch_reference(path)
    assert load_touch_reference(path) is None
    assert load_saved_distance_cm(path, 60.0) == 50.0

    # 旧形式(distance_cmのみ)のファイルも不正値として None
    path.write_text('{"distance_cm": 55.0}', encoding="utf-8")
    assert load_touch_reference(path) is None
    assert load_saved_distance_cm(path, 60.0) == 55.0


def test_finger_3d_ratio_mode_with_virtual_touch_reference():
    """Zキー較正後の仮想平面: touch_distance_m を参照した比率ベース推定.

    Zキーで平面 D=0.8m に手があり l0=100px を記録した後、Up/Down で平面を
    0.6m に移した場合を模擬する。物理的手がかり focal×手幅 = D×l0 は不変:
    l_px=80px の手は z = 0.8×100/80 = 1.0m、h = 0.6 − 1.0 = −0.4(平面の奥)。
    """
    K = _make_K()
    calib = build_virtual_plane_calibration(K, 640, 480, 0.8)
    calib.l_px_at_touch = 100.0
    calib.touch_distance_m = 0.8
    # Up/Down で平面距離を移動した直後の状態を模擬
    calib.plane_distance_cam = 0.6

    estimator = Finger3DEstimator(calib, palm_width_m=0.085)
    landmarks = {
        8: (0.5, 0.5),                    # 人差し指TIP(画像中央)
        5: (0.5 - 40 / 640, 0.5),         # 人差し指MCP
        17: (0.5 + 40 / 640, 0.5),        # 小指MCP
    }
    est = estimator.estimate(landmarks, 640, 480)
    assert est is not None
    assert est["depth_m"] == pytest.approx(1.0, abs=0.02)
    # 手は平面の奥: 符号付き距離 h は負(カメラ→平面→手の位置関係)
    assert est["distance_plane_m"] == pytest.approx(0.6 - 1.0, abs=0.02)

    # 手が平面に近づく(カメラに近づく, l_px 増大)と h が 0 に近づく
    landmarks2 = {
        8: (0.5, 0.5),
        5: (0.5 - 45 / 640, 0.5),
        17: (0.5 + 45 / 640, 0.5),
    }
    est2 = estimator.estimate(landmarks2, 640, 480)
    z2 = 0.8 * 100.0 / 90.0  # l_px=90px
    assert est2["distance_plane_m"] == pytest.approx(0.6 - z2, abs=0.02)
    assert est2["distance_plane_m"] > est["distance_plane_m"]


def test_finger_3d_ratio_mode_matches_legacy_formula_without_touch_distance():
    """touch_distance_m=0 の実在平面では従来式と同一の結果になる."""
    K = _make_K()
    distance = 1.0
    calib = build_virtual_plane_calibration(K, 640, 480, distance)
    calib.l_px_at_touch = 100.0  # touch_distance_m は 0 のまま

    estimator = Finger3DEstimator(calib, palm_width_m=0.085)
    landmarks = {
        8: (0.5, 0.5),
        5: (0.5 - 50 / 640, 0.5),
        17: (0.5 + 50 / 640, 0.5),
    }
    est = estimator.estimate(landmarks, 640, 480)
    expected = distance * (1.0 - 100.0 / 100.0)  # l_px=100 → 従来式 distance×(1−l0/l)
    assert est["distance_plane_m"] == pytest.approx(expected, abs=1e-3)
