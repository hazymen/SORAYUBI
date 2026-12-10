"""PC操作反映(PCController)の単体テスト."""
from __future__ import annotations

from src.interaction.interaction_detector import InteractionDetector, InteractionState
from src.interaction.pc_controller import PCController, RecordedMouse
from src.tracking.pose_gesture import HandPose


def _detector() -> InteractionDetector:
    return InteractionDetector(
        cursor_enable_m=0.30,
        drag_start_m=0.025,
        plane_size_m=(0.5, 0.5),
    )


def test_move_only_when_pointing():
    """指しポーズ中(非押下)はカーソル移動のみ反映される."""
    mouse = RecordedMouse(screen_width=1000, screen_height=500)
    pc = PCController(mouse)
    pc.update(InteractionState.IDLE, (0.5, 0.25), reflect=True)
    assert mouse.events == [("move", 499, 124)]
    assert pc.pressed is False


def test_move_clamped_to_screen():
    """正規化座標が範囲外でも画面内にクランプされる."""
    mouse = RecordedMouse(screen_width=1000, screen_height=500)
    pc = PCController(mouse)
    pc.update(InteractionState.IDLE, (1.5, -0.2), reflect=True)
    assert mouse.events == [("move", 999, 0)]


def test_click_press_and_release_sequence():
    """グー確定(CLICK)で押下、パー戻し(ARMED)で解放される."""
    mouse = RecordedMouse()
    pc = PCController(mouse)
    pc.update(InteractionState.ARMED, None, reflect=True)
    pc.update(InteractionState.CLICK, (0.4, 0.4), reflect=True)
    assert ("press",) in mouse.events
    assert pc.pressed is True
    mouse.events.clear()
    pc.update(InteractionState.ARMED, (0.4, 0.4), reflect=True)
    assert ("release",) in mouse.events
    assert pc.pressed is False


def test_drag_keeps_button_pressed():
    """DRAG中は押下を維持したままカーソル移動が反映される."""
    mouse = RecordedMouse()
    pc = PCController(mouse)
    pc.update(InteractionState.CLICK, (0.3, 0.3), reflect=True)
    mouse.events.clear()
    pc.update(InteractionState.DRAG, (0.6, 0.6), reflect=True)
    assert pc.pressed is True
    # 既定画面 1920x1080: int(0.6*1919), int(0.6*1079)
    assert mouse.events == [("move", 1151, 647)]


def test_reflect_off_releases_and_stops_moving():
    """反映無効(操作停止)では移動せず、押下中なら解放する."""
    mouse = RecordedMouse()
    pc = PCController(mouse)
    pc.update(InteractionState.CLICK, (0.5, 0.5), reflect=True)
    assert pc.pressed is True
    mouse.events.clear()
    pc.update(InteractionState.CLICK, (0.5, 0.5), reflect=False)
    assert mouse.events == [("release",)]
    assert pc.pressed is False
    mouse.events.clear()
    pc.update(InteractionState.IDLE, (0.5, 0.5), reflect=False)
    assert mouse.events == []


def test_no_move_without_cursor():
    """カーソル不在(ポインティングハンド不在)では移動しないが押下は維持する."""
    mouse = RecordedMouse()
    pc = PCController(mouse)
    pc.update(InteractionState.CLICK, (0.5, 0.5), reflect=True)
    mouse.events.clear()
    pc.update(InteractionState.CLICK, None, reflect=True)
    assert mouse.events == []
    assert pc.pressed is True


def test_full_click_flow_with_state_machine():
    """状態機械と連動した一連の操作列(クリック→ドラッグ→解放)."""
    mouse = RecordedMouse(screen_width=1001, screen_height=501)
    pc = PCController(mouse)
    det = _detector()
    det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.5, 0.5))
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.5, 0.5))
    pc.update(state, (0.5, 0.5), reflect=True)
    assert pc.pressed is True

    # 平面50cm × 0.06 = 3cm 移動 -> DRAG
    state = det.update(HandPose.FIST, pointing_present=True, cursor_norm=(0.56, 0.5))
    assert state == InteractionState.DRAG
    pc.update(state, (0.56, 0.5), reflect=True)
    assert pc.pressed is True

    # パー戻し -> ARMED -> 解放
    state = det.update(HandPose.OPEN, pointing_present=True, cursor_norm=(0.56, 0.5))
    pc.update(state, (0.56, 0.5), reflect=True)
    assert pc.pressed is False
    kinds = [e[0] for e in mouse.events]
    # move(クリック位置)→press→move(ドラッグ)→move(解放位置)→release
    assert kinds == ["move", "press", "move", "move", "release"]
