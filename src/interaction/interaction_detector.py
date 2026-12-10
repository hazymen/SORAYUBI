"""両手方式のカーソル/クリック/ドラッグ状態機械 (design.md §8)."""
from __future__ import annotations

from enum import Enum, auto

from src.tracking.pose_gesture import HandPose


class InteractionState(Enum):
    IDLE = auto()
    ARMED = auto()
    CLICK = auto()
    DRAG = auto()


class InteractionDetector:
    """コントロールハンドのポーズとポインティングハンドの存在に基づく状態機械(距離非依存).

    距離はカーソル表示ゲート(is_cursor_enabled)とドラッグ開始閾値の
    平面実寸換算のみに使用し、パー認識/グー遷移自体には関与しない。
    """

    def __init__(
        self,
        cursor_enable_m: float,
        far_side: bool = False,
        drag_start_m: float | None = None,
        plane_size_m: tuple[float, float] | None = None,
    ):
        # カーソル表示ゲート距離(m)。far_side の符号規約は design.md §15.4
        self.cursor_enable_m = cursor_enable_m
        self.far_side = far_side
        # ドラッグ開始移動量(m)と平面実寸。unit モード(スケール未確定)は
        # 実寸不明のため None でドラッグ判定を無効化する(§8)
        self.drag_start_m = drag_start_m
        self.plane_size_m = plane_size_m
        self.state = InteractionState.IDLE
        # クリック成立(グー確定)時のポインティング位置。ドラッグ移動量の基準点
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

    def _moved_beyond_threshold(self, cursor_norm: tuple[float, float]) -> bool:
        """クリック成立位置からの指し位置移動がドラッグ開始閾値を超えたか."""
        if (
            self.click_norm is None
            or self.drag_start_m is None
            or self.plane_size_m is None
        ):
            return False
        w, h = self.plane_size_m
        dx = (cursor_norm[0] - self.click_norm[0]) * w
        dy = (cursor_norm[1] - self.click_norm[1]) * h
        return (dx * dx + dy * dy) ** 0.5 >= self.drag_start_m

    def update(
        self,
        control_pose: HandPose | None,
        control_lost: bool = False,
        control_reset: bool = False,
        pointing_present: bool = False,
        cursor_norm: tuple[float, float] | None = None,
    ) -> InteractionState:
        """1フレームの状態を更新.

        Args:
            control_pose: コントロールハンドのデバウンス済みポーズ。
                None は当フレーム観測不能(猶予内の欠損/役割判定不能)。
            control_lost: コントロールハンドの前提喪失(途切れが猶予超過)。
            control_reset: コントロールハンドの同一性変化(役割の付け替え)。
            pointing_present: ポインティングハンド(指しポーズ確定)の存在。
            cursor_norm: ポインティングハンドの平滑化済みカーソル正規化座標。
        """
        if control_lost:
            self.state = InteractionState.IDLE
            self.click_norm = None
            return self.state

        if control_reset:
            # コントロールハンドが別の手に付け替わったため状態を積み直す
            self.state = InteractionState.IDLE
            self.click_norm = None
            return self.state

        if control_pose is None:
            # 猶予内の観測不能: 状態を保持する(楽観ホールド、§7.3)
            return self.state

        if self.state == InteractionState.IDLE:
            if control_pose == HandPose.OPEN:
                self.state = InteractionState.ARMED

        elif self.state == InteractionState.ARMED:
            if control_pose == HandPose.FIST:
                if pointing_present and cursor_norm is not None:
                    self.state = InteractionState.CLICK
                    # クリック成立位置を記録(ドラッグ移動量の基準点、§8)
                    self.click_norm = cursor_norm
                else:
                    # グー確定時にポインティングハンド不在 → クリック不成立。
                    # 再びパー認識からやり直す(§7.3)
                    self.state = InteractionState.IDLE
            elif control_pose in (HandPose.NEUTRAL, HandPose.POINTING):
                # パー→グーの連続遷移が崩れた(中間ポーズ確定/指しポーズ化)ため
                # 前提を喪失。再パー認識が必要(§7.3)
                self.state = InteractionState.IDLE

        elif self.state in (InteractionState.CLICK, InteractionState.DRAG):
            if control_pose == HandPose.FIST:
                # クリック判定キープ。ポインティングの動きには影響されない(§8)
                if (
                    self.state == InteractionState.CLICK
                    and cursor_norm is not None
                    and self._moved_beyond_threshold(cursor_norm)
                ):
                    self.state = InteractionState.DRAG
            elif control_pose == HandPose.OPEN:
                # グー→パーの戻し(マウスボタンを離す動作)。再クリック可能
                self.state = InteractionState.ARMED
                self.click_norm = None
            else:
                # 非グー確定(中間/指しポーズ)でクリック判定解除
                self.state = InteractionState.IDLE
                self.click_norm = None

        return self.state

    def reset(self):
        self.state = InteractionState.IDLE
        self.click_norm = None
