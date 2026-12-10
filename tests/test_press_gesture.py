"""押し込み検出の単体テスト."""
from __future__ import annotations

import numpy as np
import pytest

from src.tracking.press_gesture import PressDetector


def _rotate(v: np.ndarray, bend_rad: float) -> np.ndarray:
    """ベクトル v を x 軸回りに bend_rad 回転する."""
    c, s = np.cos(bend_rad), np.sin(bend_rad)
    axis = np.array([1.0, 0.0, 0.0])
    return v * c + np.cross(axis, v) * s


def _world(bends: tuple[float, float, float], mcp_id: int = 5) -> dict[int, tuple]:
    """関節屈曲角 bends=(mcp, pip, dip) の手指 world landmarks を合成.

    各ボーン長 0.04m。手首(0)から手指方向(+z)に伸ばし、各関節で
    指定角度だけ折り曲げる。関節角度の合計は bends の総和になる。
    mcp_id は対象指の MCP ランドマークID(既定は人差し指=5)。
    """
    length = 0.04
    pts: dict[int, tuple] = {0: (0.0, 0.0, 0.0)}
    p = np.array([0.0, 0.0, length])
    pts[mcp_id] = tuple(p)
    direction = np.array([0.0, 0.0, 1.0])
    for lid, bend in zip((mcp_id + 1, mcp_id + 2, mcp_id + 3), bends):
        direction = _rotate(direction, np.radians(bend))
        p = p + direction * length
        pts[lid] = tuple(p)
    return pts


def _detector(**kwargs) -> PressDetector:
    params: dict = dict(
        press_on_deg=90.0,
        press_off_deg=60.0,
        press_debounce_frames=1,
        release_debounce_frames=1,
        angle_alpha=1.0,
    )
    params.update(kwargs)
    return PressDetector(**params)


def test_curl_deg_computation():
    assert PressDetector.curl_deg(_world((0.0, 0.0, 0.0))) == pytest.approx(0.0, abs=1e-6)
    assert PressDetector.curl_deg(_world((30.0, 60.0, 90.0))) == pytest.approx(180.0, abs=1e-4)
    assert PressDetector.curl_deg(None) is None
    assert PressDetector.curl_deg({}) is None


def test_curl_deg_custom_finger_ids():
    """curl_deg は指IDを指定して任意の指の関節屈曲角を算出できる."""
    w = _world((30.0, 40.0, 30.0), mcp_id=9)
    assert PressDetector.curl_deg(w, (9, 10, 11, 12)) == pytest.approx(100.0, abs=1e-4)


def test_press_on_and_release():
    det = _detector()
    det.update(_world((0.0, 0.0, 0.0)))
    assert det.update(_world((30.0, 40.0, 40.0))) is True   # 合計 110° >= 90°
    assert det.update(_world((0.0, 0.0, 0.0))) is False


def test_hysteresis_between_thresholds():
    """押し込み後、press_off〜press_on の間は状態維持."""
    det = _detector()
    det.update(_world((0.0, 0.0, 0.0)))
    assert det.update(_world((30.0, 40.0, 40.0))) is True    # 110°
    assert det.update(_world((25.0, 25.0, 20.0))) is True    # 70°: 帯内で維持


def test_press_debounce():
    det = _detector(press_debounce_frames=3)
    det.update(_world((0.0, 0.0, 0.0)))
    assert det.update(_world((30.0, 40.0, 40.0))) is False
    assert det.update(_world((30.0, 40.0, 40.0))) is False
    assert det.update(_world((30.0, 40.0, 40.0))) is True


def test_release_debounce():
    det = _detector(release_debounce_frames=3)
    det.update(_world((0.0, 0.0, 0.0)))
    det.update(_world((30.0, 40.0, 40.0)))
    assert det.update(_world((0.0, 0.0, 0.0))) is True
    assert det.update(_world((0.0, 0.0, 0.0))) is True
    assert det.update(_world((0.0, 0.0, 0.0))) is False


def test_absolute_angle_judgement():
    """ARMED 時にすでに指が曲がっていても絶対角度で判定する(基準角は存在しない)."""
    det = _detector()
    assert det.update(_world((20.0, 20.0, 20.0))) is False   # 合計 60°
    assert det.update(_world((35.0, 35.0, 30.0))) is True    # 合計 100°


def test_ema_smoothing():
    """angle_alpha < 1 のとき角度が EMA 平滑化される."""
    det = _detector(angle_alpha=0.5)
    det.update(_world((0.0, 0.0, 0.0)))
    det.update(_world((60.0, 60.0, 60.0)))   # EMA: (0+180)/2 = 90
    assert det.angle_deg == pytest.approx(90.0, abs=1e-6)
    assert det.update(_world((60.0, 60.0, 60.0))) is True    # EMA: 135 >= 90


def test_missing_world_releases():
    det = _detector(release_debounce_frames=2)
    det.update(_world((0.0, 0.0, 0.0)))
    det.update(_world((30.0, 40.0, 40.0)))
    assert det.update(None) is True     # 1フレーム欠損では維持
    assert det.update(None) is False    # 2フレームで解除


def test_reset():
    det = _detector()
    det.update(_world((0.0, 0.0, 0.0)))
    det.update(_world((30.0, 40.0, 40.0)))
    det.reset()
    assert det.pressed is False
    assert det.angle_deg is None
