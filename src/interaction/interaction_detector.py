"""ポーズ・押し込みに基づくカーソル/クリック/ドラッグの状態機械 (design.md §8)."""
from __future__ import annotations

from enum import Enum, auto

from src.tracking.pose_gesture import HandPose


class InteractionState(Enum):
    IDLE = auto()
    ARMED = auto()
    CLICK = auto()
    DRAG = auto()


class InteractionDetector:
    """手のポーズと押し込みに基づく状態機械(距離非依存).

    距離はカーソル表示ゲート(is_cursor_enabled)のみに使用し、
    状態遷移には関与しない。
    """

    def __init__(self, cursor_enable_m: float, far_side: bool = False):
        # カーソル表示ゲート距離(m)。far_side の符号規約は design.md §15.4
        self.cursor_enable_m = cursor_enable_m
        self.far_side = far_side
        self.state = InteractionState.IDLE
        # 押し込みON瞬間のカーソル位置(押し込み中のカーソル固定表示用)
        self.click_norm: tuple[float, float] | None = None

    def is_cursor_enabled(self, distance_plane_m: float | None) -> bool:
        """カーソル表示ゲート(far_side の符号規約を反映。状態遷移には非関与).

        実在平面モード: h ≤ cursor_enable_m(平面の手前側).
        仮想平面モード: −h ≤ cursor_enable_m(平面の奥側の距離).
        """
        if distance_plane_m is None:
            return False
        h = -float(distance_plane_m) if self.far_side else float(distance_plane_m)
        return h <= self.cursor_enable_m

    def update(
        self,
        pose: HandPose | None,
        pressed: bool,
        cursor_norm: tuple[float, float] | None,
    ) -> InteractionState:
        """1フレームの状態を更新.

        Args:
            pose: デバウンス済みポーズ。None は手消失。
            pressed: デバウンス済み押し込み状態。
            cursor_norm: 平滑化済みカーソル正規化座標。
        """
        if pose is None:
            self.state = InteractionState.IDLE
            self.click_norm = None
            return self.state

        if self.state == InteractionState.IDLE:
            # 厳密経路: クリックポーズ確立のみ ARMED へ(直接ドラッグポーズは不可)
            if pose == HandPose.CLICK_POSE:
                self.state = InteractionState.ARMED

        elif self.state == InteractionState.ARMED:
            if pose == HandPose.DRAG_POSE:
                self.state = InteractionState.DRAG
            elif pressed and pose == HandPose.CLICK_POSE:
                self.state = InteractionState.CLICK
                # 押し込み中のカーソル固定位置を記録(design.md §2)
                self.click_norm = cursor_norm
            elif pose == HandPose.NEUTRAL:
                self.state = InteractionState.IDLE

        elif self.state == InteractionState.CLICK:
            if pose == HandPose.NEUTRAL:
                self.state = InteractionState.IDLE
                self.click_norm = None
            elif not pressed:
                # 押し込み戻しで解除(再クリック可能)。親指を開いて CLICK_POSE を
                # 崩した場合も pressed=False となるため同じ経路で解除扱い。
                self.state = InteractionState.ARMED
                self.click_norm = None

        elif self.state == InteractionState.DRAG:
            if pose == HandPose.CLICK_POSE:
                # 親指を閉じてドラッグ終了
                self.state = InteractionState.ARMED
            elif pose == HandPose.NEUTRAL:
                self.state = InteractionState.IDLE

        return self.state

    def reset(self):
        self.state = InteractionState.IDLE
        self.click_norm = None
