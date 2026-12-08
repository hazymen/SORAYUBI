"""押し込み検出の単体テスト."""
from __future__ import annotations

import numpy as np
import pytest

from src.tracking.press_gesture import PressDetector


def _world(pitch_deg: float) -> dict[int, tuple]:
    """中指MCP(9)が手首(0)から pitch_deg 傾いた world landmarks を合成.

    PressDetector.pitch_deg の定義 atan2(dz, -dy) が pitch_deg となるベクトルを配置する。
    """
    rad = np.radians(pitch_deg)
    length = 0.08
    dz = length * np.sin(rad)
    dy = -length * np.cos(rad)
    return {0: (0.0, 0.0, 0.0), 9: (0.0, float(dy), float(dz))}


def _detector(**kwargs) -> PressDetector:
    params: dict = dict(
        press_on_deg=12.0,
        press_off_deg=6.0,
        press_debounce_frames=1,
        release_debounce_frames=1,
        pitch_alpha=1.0,
        reference_adapt_rate=0.0,
    )
    params.update(kwargs)
    return PressDetector(**params)


def test_pitch_deg_computation():
    assert PressDetector.pitch_deg(_world(0.0)) == pytest.approx(0.0, abs=1e-6)
    assert PressDetector.pitch_deg(_world(90.0)) == pytest.approx(90.0, abs=1e-6)
    assert PressDetector.pitch_deg(None) is None
    assert PressDetector.pitch_deg({}) is None


def test_press_on_and_release():
    det = _detector()
    det.update(_world(0.0))
    assert det.update(_world(20.0)) is True
    assert det.update(_world(0.0)) is False


def test_hysteresis_between_thresholds():
    """押し込み後、press_off〜press_on の間は状態維持."""
    det = _detector()
    det.update(_world(0.0))
    assert det.update(_world(20.0)) is True
    assert det.update(_world(9.0)) is True


def test_press_debounce():
    det = _detector(press_debounce_frames=3)
    det.update(_world(0.0))
    assert det.update(_world(20.0)) is False
    assert det.update(_world(20.0)) is False
    assert det.update(_world(20.0)) is True


def test_release_debounce():
    det = _detector(release_debounce_frames=3)
    det.update(_world(0.0))
    det.update(_world(20.0))
    assert det.update(_world(0.0)) is True
    assert det.update(_world(0.0)) is True
    assert det.update(_world(0.0)) is False


def test_reference_captured_on_arm():
    """ARMED 確立直後の最初のサンプルが基準角になる(すでに傾いていても判定は相対)."""
    det = _detector()
    det.update(_world(15.0))                 # 基準 15°
    assert det.update(_world(25.0)) is False  # +10° < 12°
    assert det.update(_world(30.0)) is True   # +15° >= 12°


def test_reference_adapts_to_drift():
    """静止時(偏差 ≤ press_off)は基準角が姿勢へ追従し、ドリフト後の絶対角度では誤爆発しない."""
    det = _detector(reference_adapt_rate=1.0)
    det.update(_world(0.0))
    det.update(_world(5.0))                 # 基準が 5° へ追従
    det.update(_world(5.0))                 # 偏差 0
    assert det.update(_world(15.0)) is False  # +10° < 12°


def test_reference_not_adapted_in_dead_zone():
    """press_off〜press_on の帯では基準角を追従しない(ゆっくり押し込みが吸収されない).

    初期実装は帯でも追従していたため、ゆっくり押し込むと基準が追従して
    押し込みONにならない事象があった。
    """
    det = _detector(reference_adapt_rate=1.0)
    det.update(_world(0.0))
    det.update(_world(9.0))                  # 偏差 9°(帯内): 基準は凍結
    assert det.update(_world(9.0)) is False   # 偏差は 9° のまま(追従しない)
    assert det.update(_world(13.0)) is True   # 12°超えで ON


def test_reference_frozen_while_pressed():
    """押し込み中は基準角が凍結され、戻し後の再押し込みは凍結基準から判定される."""
    det = _detector(reference_adapt_rate=1.0)
    det.update(_world(0.0))
    det.update(_world(20.0))                 # ON、基準 0° のまま凍結
    det.update(_world(20.0))                 # 押し込み継続中も基準凍結
    det.update(_world(0.0))                 # OFF
    assert det.update(_world(13.0)) is True   # 凍結基準 0° から +13° で再ON


def test_missing_world_releases():
    det = _detector(release_debounce_frames=2)
    det.update(_world(0.0))
    det.update(_world(20.0))
    assert det.update(None) is True     # 1フレーム欠損では維持
    assert det.update(None) is False    # 2フレームで解除


def test_wrap_around():
    """手指下向き姿勢(±180°境界付近)でも折り返し補正で押し込みを追える."""
    det = _detector()
    det.update(_world(170.0))                # 基準 +170°
    assert det.update(_world(-170.0)) is True  # 最短経路 +20°


def test_reset_recaptures_reference():
    det = _detector()
    det.update(_world(0.0))
    det.update(_world(20.0))
    det.reset()
    assert det.pressed is False
    det.update(_world(30.0))                 # 再ARMED: 30° が新基準
    assert det.update(_world(45.0)) is True   # +15°
