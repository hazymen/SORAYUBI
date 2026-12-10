"""PC操作反映: カーソル移動・クリックをマウス操作として注入 (design.md §2).

操作開始中のみ有効。状態機械(§8)と連動し、
CLICK/DRAG(グー確定キープ)でマウス左ボタン押下を維持、OPEN戻しで解放する.
"""
from __future__ import annotations

import ctypes

from src.interaction.interaction_detector import InteractionState


def _primary_screen_size() -> tuple[int, int]:
    """プライマリモニタの画面サイズ(px)を取得."""
    user32 = ctypes.windll.user32  # Windows前提
    return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))


class RecordedMouse:
    """テスト用バックエンド. 注入した操作を記録するのみ."""

    def __init__(self, screen_width: int = 1920, screen_height: int = 1080):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.events: list[tuple] = []

    def move(self, x: int, y: int):
        self.events.append(("move", x, y))

    def press(self):
        self.events.append(("press",))

    def release(self):
        self.events.append(("release",))


class PynputMouse:
    """pynput バックエンド. カーソル移動と左ボタン押下/解放を行う."""

    def __init__(self):
        from pynput.mouse import Button, Controller

        self._controller = Controller()
        self._button = Button.left
        w, h = _primary_screen_size()
        self.screen_width = max(1, w)
        self.screen_height = max(1, h)

    def move(self, x: int, y: int):
        self._controller.position = (x, y)

    def press(self):
        self._controller.press(self._button)

    def release(self):
        self._controller.release(self._button)


class PCController:
    """状態機械の出力をPC操作へ反映する.

    update() を毎フレーム呼び出す。反映条件(reflect)は main 側で判定し、
    カーソル位置(cursor_norm)はポインティングハンドの平滑化済み正規化座標を渡す.
    """

    def __init__(self, backend: PynputMouse | RecordedMouse):
        self.backend = backend
        self.pressed = False
        self.screen_width = backend.screen_width
        self.screen_height = backend.screen_height

    def update(
        self,
        state: InteractionState,
        cursor_norm: tuple[float, float] | None,
        reflect: bool,
    ):
        """1フレーム分のPC操作を反映.

        Args:
            state: インタラクション状態機械の現在状態(§8).
            cursor_norm: ポインティングハンドのカーソル正規化座標。不在時は None。
            reflect: 操作反映が有効か(操作開始中かつ距離ゲート/押下中を満たす).
        """
        if not reflect:
            self._ensure_released()
            return

        clicking = state in (InteractionState.CLICK, InteractionState.DRAG)
        if cursor_norm is not None:
            self._move(cursor_norm)
        if clicking and not self.pressed:
            self.backend.press()
            self.pressed = True
        elif not clicking and self.pressed:
            self.backend.release()
            self.pressed = False

    def _move(self, cursor_norm: tuple[float, float]):
        nx = min(1.0, max(0.0, float(cursor_norm[0])))
        ny = min(1.0, max(0.0, float(cursor_norm[1])))
        x = int(nx * (self.screen_width - 1))
        y = int(ny * (self.screen_height - 1))
        self.backend.move(x, y)

    def _ensure_released(self):
        if self.pressed:
            self.backend.release()
            self.pressed = False

    def stop(self):
        """操作停止. 押下中なら解放する."""
        self._ensure_released()
