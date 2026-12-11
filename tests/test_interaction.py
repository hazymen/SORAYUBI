"""インタラクション状態機械の単体テスト(両手方式, design.md §8)."""
from __future__ import annotations

from src.interaction.interaction_detector import (
    InteractionDetector,
    InteractionState,
    is_cursor_active,
)
from src.tracking.pose_gesture import HandPose


def _detector(**kwargs) -> InteractionDetector:
    """平面50cm角、ドラッグ閾値2.5cm(正規化0.05相当)の検出器."""
    params: dict = dict(
        cursor_enable_m=0.30,
        drag_start_m=0.025,
        plane_size_m=(0.5, 0.5),
    )
    params.update(kwargs)
    return InteractionDetector(**params)


def _establish_click(det: InteractionDetector) -> InteractionState:
    """OPEN確定→FIST確定で CLICK まで進める."""
    det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    return det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.5, 0.5))


def test_idle_to_armed_on_open():
    det = _detector()
    state = det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.ARMED


def test_armed_to_click_records_click_position():
    det = _detector()
    det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.6, 0.4))
    assert state == InteractionState.CLICK
    # クリック成立位置がドラッグ移動量の基準点として記録される(§8)
    assert det.click_norm == (0.6, 0.4)


def test_armed_to_click_fails_without_pointing_hand():
    """グー確定時にポインティングハンドが映っていないとクリック不成立(§7.3)."""
    det = _detector()
    det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    state = det.update(HandPose.FIST, pointing_present=False, cursor_norm=None)
    assert state == InteractionState.IDLE
    # 再パー認識からやり直し
    state = det.update(HandPose.FIST, pointing_present=False, cursor_norm=None)
    assert state == InteractionState.IDLE


def test_click_held_while_fist():
    """グー確定が続く限りクリック判定をキープ. ポインティングの在否に影響されない(§8)."""
    det = _detector()
    assert _establish_click(det) == InteractionState.CLICK
    # ポインティングハンドが一時的に映らなくなってもキープ継続(§7.3)
    state = det.update(HandPose.FIST, pointing_present=False, cursor_norm=None)
    assert state == InteractionState.CLICK
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.CLICK


def test_click_release_to_armed_on_open():
    """グー→パーの戻し(マウスボタンを離す動作)で ARMED へ復帰、再クリック可能."""
    det = _detector()
    _establish_click(det)
    state = det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.ARMED
    assert det.click_norm is None
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.CLICK


def test_click_release_to_idle_on_neutral():
    """非グー確定(中間ポーズ)でクリック判定解除. 再パー認識が必要."""
    det = _detector()
    _establish_click(det)
    state = det.update(HandPose.NEUTRAL, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.IDLE
    assert det.click_norm is None


def test_armed_broken_by_intermediate_pose():
    """パー認識後に中間ポーズが確定すると前提喪失. その後のグーでもクリック不成立(§7.3)."""
    det = _detector()
    det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    state = det.update(HandPose.NEUTRAL, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.IDLE
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.IDLE


def test_drag_starts_on_movement_beyond_threshold():
    """クリック判定キープ中に指し位置が閾値(2.5cm)を超えて移動するとドラッグ."""
    det = _detector()
    _establish_click(det)
    # 平面50cm × 0.02正規化 = 1cm: 閾値未満
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.52, 0.5))
    assert state == InteractionState.CLICK
    # 平面50cm × 0.06正規化 = 3cm: 閾値超過
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.56, 0.5))
    assert state == InteractionState.DRAG


def test_drag_held_until_release():
    det = _detector()
    _establish_click(det)
    det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.6, 0.5))
    # ドラッグ中は指し位置が戻っても DRAG を維持(解除まで維持、§8)
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.DRAG
    state = det.update(HandPose.FIST, pointing_present=False, cursor_norm=None)
    assert state == InteractionState.DRAG
    state = det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.ARMED


def test_drag_cannot_start_in_unit_mode():
    """スケール未確定(unit)モードでは平面実寸不明のためドラッグ判定は無効(§8)."""
    det = _detector(drag_start_m=None, plane_size_m=None)
    det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.5, 0.5))
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.9, 0.5))
    assert state == InteractionState.CLICK


def test_hold_on_unobservable_control_hand():
    """コントロールハンドが猶予内の欠損(観測不能)でも状態を保持する(§7.3)."""
    det = _detector()
    _establish_click(det)
    state = det.update(None, pointing_present=False, cursor_norm=None)
    assert state == InteractionState.CLICK
    assert det.click_norm == (0.5, 0.5)
    # ARMED も同様に保持
    det2 = _detector()
    det2.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    state = det2.update(None, pointing_present=False, cursor_norm=None)
    assert state == InteractionState.ARMED


def test_control_lost_resets_to_idle():
    """コントロールハンドの途切れが猶予を超過すると前提喪失で IDLE."""
    det = _detector()
    _establish_click(det)
    state = det.update(None, control_lost=True, pointing_present=False, cursor_norm=None)
    assert state == InteractionState.IDLE
    assert det.click_norm is None


def test_control_reset_resets_state():
    """コントロールハンドの同一性変化(役割の付け替え)で状態をリセット."""
    det = _detector()
    _establish_click(det)
    state = det.update(
        HandPose.OPEN, control_reset=True, pointing_present=True, cursor_norm=(0.5, 0.5)
    )
    assert state == InteractionState.IDLE
    assert det.click_norm is None


def test_fist_in_idle_waits_for_armed():
    """IDLE でいきなりグーになっても ARMED を経由しない限りクリックにならない(§7.3)."""
    det = _detector()
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.5, 0.5))
    assert state == InteractionState.IDLE


def test_click_kept_regardless_of_cursor_gate_distance():
    """状態機械は距離非依存: カーソルゲート距離を超えても CLICK は維持される(§8)."""
    det = _detector()
    _establish_click(det)
    # 移動量は閾値未満(1cm)だが、指し位置はゲート(30cm)を超える遠さを模擬
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.52, 0.5))
    assert state == InteractionState.CLICK


def test_is_cursor_enabled_gate():
    det = _detector()
    assert det.is_cursor_enabled(0.20) is True
    assert det.is_cursor_enabled(0.40) is False
    assert det.is_cursor_enabled(None) is False


def test_is_cursor_active():
    """ARMED/CLICK/DRAG は距離に係わらずカーソル連動、IDLE は非反映(§8)."""
    assert is_cursor_active(InteractionState.IDLE) is False
    assert is_cursor_active(InteractionState.ARMED) is True
    assert is_cursor_active(InteractionState.CLICK) is True
    assert is_cursor_active(InteractionState.DRAG) is True


def test_reset():
    det = _detector()
    _establish_click(det)
    det.reset()
    assert det.state == InteractionState.IDLE
    assert det.click_norm is None
