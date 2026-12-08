"""インタラクション状態機械の単体テスト."""
from __future__ import annotations

from src.interaction.interaction_detector import InteractionDetector, InteractionState
from src.tracking.pose_gesture import HandPose


def test_idle_to_armed():
    det = InteractionDetector(cursor_enable_m=0.30)
    state = det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    assert state == InteractionState.ARMED


def test_armed_to_click_records_frozen_cursor():
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    state = det.update(HandPose.CLICK_POSE, True, (0.6, 0.4))
    assert state == InteractionState.CLICK
    # 押し込みON瞬間のカーソル位置が固定表示用に記録される(§2)
    assert det.click_norm == (0.6, 0.4)


def test_click_release_then_reclick():
    """押し込み戻しで解除され、再度押し込み可能."""
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    state = det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    assert state == InteractionState.ARMED
    assert det.click_norm is None
    state = det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    assert state == InteractionState.CLICK


def test_armed_to_drag_strict_path():
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    state = det.update(HandPose.DRAG_POSE, False, (0.5, 0.5))
    assert state == InteractionState.DRAG


def test_direct_drag_from_idle_not_allowed():
    """厳密経路: IDLE で直接 DRAG_POSE になっても DRAG にならない."""
    det = InteractionDetector(cursor_enable_m=0.30)
    state = det.update(HandPose.DRAG_POSE, False, (0.5, 0.5))
    assert state == InteractionState.IDLE


def test_drag_to_armed_on_thumb_close():
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    det.update(HandPose.DRAG_POSE, False, (0.5, 0.5))
    state = det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    assert state == InteractionState.ARMED


def test_drag_to_idle_on_neutral():
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    det.update(HandPose.DRAG_POSE, False, (0.5, 0.5))
    state = det.update(HandPose.NEUTRAL, False, (0.5, 0.5))
    assert state == InteractionState.IDLE


def test_armed_to_idle_on_neutral():
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    state = det.update(HandPose.NEUTRAL, False, (0.5, 0.5))
    assert state == InteractionState.IDLE


def test_click_thumb_open_releases_then_drag_ready():
    """押し込み中に親指を開くと解除扱い(ARMED経由)、次フレームでDRAGへ."""
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    state = det.update(HandPose.DRAG_POSE, False, (0.5, 0.5))
    assert state == InteractionState.ARMED
    state = det.update(HandPose.DRAG_POSE, False, (0.6, 0.5))
    assert state == InteractionState.DRAG


def test_click_to_idle_on_neutral():
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    state = det.update(HandPose.NEUTRAL, False, (0.5, 0.5))
    assert state == InteractionState.IDLE
    assert det.click_norm is None


def test_pressed_in_idle_waits_for_armed():
    """IDLE で押し込みが同時に来ても遷移は1フレーム1回: ARMED を経て CLICK."""
    det = InteractionDetector(cursor_enable_m=0.30)
    state = det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    assert state == InteractionState.ARMED
    state = det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    assert state == InteractionState.CLICK


def test_hand_lost_resets_to_idle():
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    state = det.update(None, False, None)
    assert state == InteractionState.IDLE
    assert det.click_norm is None


def test_distance_does_not_affect_states():
    """状態機械は距離非依存: 距離を入力としないため巨大な距離でも CLICK は維持される."""
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    # 押し込み中の距離変動(傾きによる推定崩れを想定)は状態に影響しない
    state = det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    assert state == InteractionState.CLICK


def test_is_cursor_enabled_gate():
    det = InteractionDetector(cursor_enable_m=0.30)
    assert det.is_cursor_enabled(0.20) is True
    assert det.is_cursor_enabled(0.40) is False
    assert det.is_cursor_enabled(None) is False


def test_is_cursor_enabled_far_side():
    """仮想平面モード(far_side)のカーソルゲート符号規約(§15.4)."""
    det = InteractionDetector(cursor_enable_m=0.30, far_side=True)
    assert det.is_cursor_enabled(-0.20) is True    # 平面の奥20cm: 有効
    assert det.is_cursor_enabled(-0.40) is False   # 平面の奥40cm: 無効
    assert det.is_cursor_enabled(0.03) is True      # 手前側: ゲートは通す


def test_reset():
    det = InteractionDetector(cursor_enable_m=0.30)
    det.update(HandPose.CLICK_POSE, False, (0.5, 0.5))
    det.update(HandPose.CLICK_POSE, True, (0.5, 0.5))
    det.reset()
    assert det.state == InteractionState.IDLE
    assert det.click_norm is None
