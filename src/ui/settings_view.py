"""設定ウィンドウUI (design.md §9).

カメラ映像+判定範囲表示、ポインティング位置表示、操作ボタン列を
1枚のキャンバスに合成する. 日本語表示は PIL の TTF レンダリングを使用する
(cv2.putText は ASCII のみ対応のため).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ウィンドウタイトルは ASCII のみ。OpenCV HighGUI(Windows) はタイトルを ANSI 扱いするため
# 日本語タイトルは文字化けし、終了監視の FindWindowW でも一致しなくなる。
WINDOW_TITLE = "SORAYUBI Settings"

MARGIN = 8
BAR_HEIGHT = 64
WINDOW_WIDTH = 1280
RIGHT_COL_WIDTH = 312

CAMERA_AREA = (MARGIN, MARGIN, WINDOW_WIDTH - RIGHT_COL_WIDTH - 3 * MARGIN, 531)
SCREEN_AREA = (WINDOW_WIDTH - RIGHT_COL_WIDTH - MARGIN, MARGIN, RIGHT_COL_WIDTH, 175)
STATUS_AREA = (WINDOW_WIDTH - RIGHT_COL_WIDTH - MARGIN, MARGIN + SCREEN_AREA[3] + 8,
               RIGHT_COL_WIDTH, CAMERA_AREA[3] - SCREEN_AREA[3] - 16)
BAR_AREA = (MARGIN, MARGIN + CAMERA_AREA[3] + MARGIN, WINDOW_WIDTH - 2 * MARGIN, BAR_HEIGHT)
WINDOW_HEIGHT = BAR_AREA[1] + BAR_HEIGHT + MARGIN

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/YuGothR.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
]


@dataclass
class Button:
    """オンスクリーンボタン."""

    id: str
    label: str
    rect: tuple[int, int, int, int]  # x, y, w, h
    enabled: bool = True
    color: tuple = (70, 70, 70)      # BGR
    text_color: tuple = (255, 255, 255)

    def contains(self, x: int, y: int) -> bool:
        bx, by, bw, bh = self.rect
        return bx <= x < bx + bw and by <= y < by + bh


class SettingsView:
    """設定ウィンドウの描画と入力座標変換."""

    def __init__(self, camera_size: tuple[int, int], screen_size: tuple[int, int]):
        self.camera_size = camera_size
        self.screen_size = screen_size
        self.width = WINDOW_WIDTH
        self.height = WINDOW_HEIGHT
        self._fonts: dict[int, ImageFont.FreeTypeFont | None] = {}
        self._font_path = self._find_font()
        # カメラ映像のアスペクト比維持スケールと表示原点
        fw, fh = camera_size
        ax, ay, aw, ah = CAMERA_AREA
        scale = min(aw / fw, ah / fh)
        self._cam_scale = scale
        self._cam_dw = int(fw * scale)
        self._cam_dh = int(fh * scale)
        self._cam_dx = ax + (aw - self._cam_dw) // 2
        self._cam_dy = ay + (ah - self._cam_dh) // 2

    @staticmethod
    def _find_font() -> str | None:
        for path in _FONT_CANDIDATES:
            try:
                if Path(path).exists():
                    return path
            except OSError:
                continue
        return None

    def _font(self, size: int):
        if size not in self._fonts:
            if self._font_path is None:
                self._fonts[size] = None
            else:
                self._fonts[size] = ImageFont.truetype(self._font_path, size)
        return self._fonts[size]

    def to_camera_coords(self, mx: int, my: int) -> tuple[float, float] | None:
        """設定ウィンドウ座標 -> カメラ映像の元解像度座標. 映像領域外は None."""
        if not (self._cam_dx <= mx < self._cam_dx + self._cam_dw):
            return None
        if not (self._cam_dy <= my < self._cam_dy + self._cam_dh):
            return None
        u = (mx - self._cam_dx) / self._cam_scale
        v = (my - self._cam_dy) / self._cam_scale
        return (u, v)

    def to_display_coords(self, u: float, v: float) -> tuple[int, int]:
        """カメラ映像の元解像度座標 -> 設定ウィンドウ座標."""
        return (int(self._cam_dx + u * self._cam_scale), int(self._cam_dy + v * self._cam_scale))

    @staticmethod
    def hit_test(x: int, y: int, buttons: list[Button]) -> Button | None:
        """クリック座標がヒットした有効ボタンを返す."""
        for btn in buttons:
            if btn.enabled and btn.contains(x, y):
                return btn
        return None

    def render(
        self,
        camera_frame: np.ndarray,
        screen_canvas: np.ndarray,
        status_lines: list[tuple[str, tuple]] | None = None,
        buttons: list[Button] | None = None,
        corner_points: list[tuple[float, float]] | None = None,
    ) -> np.ndarray:
        """1フレーム分の設定ウィンドウ画像を合成.

        Args:
            camera_frame: 重畳済みカメラ映像(元解像度).
            screen_canvas: ScreenView 画像.
            status_lines: 状態表示 [(テキスト, BGR色)].
            buttons: ボタン列.
            corner_points: 4隅指定モード中のクリック済み隅(カメラ画素座標).
        """
        canvas = np.full((self.height, self.width, 3), (28, 28, 28), dtype=np.uint8)
        texts: list[tuple[int, int, str, int, tuple]] = []

        # カメラ映像(アスペクト比維持で配置)
        disp = cv2.resize(camera_frame, (self._cam_dw, self._cam_dh))
        canvas[self._cam_dy:self._cam_dy + self._cam_dh,
               self._cam_dx:self._cam_dx + self._cam_dw] = disp
        ax, ay, aw, ah = CAMERA_AREA
        cv2.rectangle(canvas, (ax, ay), (ax + aw - 1, ay + ah - 1), (90, 90, 90), 1)

        # ポインティング位置ビュー
        sx, sy, sw, sh = SCREEN_AREA
        screen = cv2.resize(screen_canvas, (sw, sh))
        canvas[sy:sy + sh, sx:sx + sw] = screen
        cv2.rectangle(canvas, (sx, sy), (sx + sw - 1, sy + sh - 1), (90, 90, 90), 1)

        # 4隅指定モードのクリック済み隅
        if corner_points:
            self._draw_corners(canvas, texts, corner_points)

        # 状態表示(右カラム幅に収まるよう折り返し)
        if status_lines:
            tx, ty = STATUS_AREA[0] + 6, STATUS_AREA[1] + 8
            max_chars = max(8, (STATUS_AREA[2] - 12) // 16)
            for text, color in status_lines:
                chunks = [text[i:i + max_chars] for i in range(0, len(text), max_chars)]
                for chunk in chunks:
                    texts.append((tx, ty, chunk, 16, color))
                    ty += 24
                ty += 6

        # ボタン列
        if buttons:
            for btn in buttons:
                self._draw_button(canvas, btn, texts)
            cv2.rectangle(canvas, (BAR_AREA[0], BAR_AREA[1]),
                          (BAR_AREA[0] + BAR_AREA[2] - 1, BAR_AREA[1] + BAR_HEIGHT - 1),
                          (70, 70, 70), 1)

        return self._draw_texts(canvas, texts)

    def _draw_corners(self, canvas, texts, corner_points):
        pts = [self.to_display_coords(u, v) for u, v in corner_points]
        for i, (px, py) in enumerate(pts):
            cv2.circle(canvas, (px, py), 6, (0, 0, 255), -1)
            texts.append((px + 8, py - 20, str(i + 1), 16, (0, 255, 255)))
        if len(pts) >= 2:
            poly = np.array(pts, np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [poly], len(pts) == 4, (0, 255, 0), 2)

    def _draw_button(self, canvas, btn: Button, texts):
        bx, by, bw, bh = btn.rect
        color = btn.color if btn.enabled else (45, 45, 45)
        text_color = btn.text_color if btn.enabled else (130, 130, 130)
        cv2.rectangle(canvas, (bx, by), (bx + bw - 1, by + bh - 1), color, -1)
        cv2.rectangle(canvas, (bx, by), (bx + bw - 1, by + bh - 1), (110, 110, 110), 1)
        # ラベル中央寄り
        font = self._font(18)
        w_est = int(len(btn.label) * 18 * 0.9) if font else len(btn.label) * 12
        tx = bx + max(4, (bw - w_est) // 2)
        ty = by + (bh - 22) // 2
        texts.append((tx, ty, btn.label, 18, text_color))

    def _draw_texts(self, canvas, texts) -> np.ndarray:
        """PIL でテキストを一括描画(フォント無し時は cv2 で ASCII のみ)."""
        if not texts:
            return canvas
        if self._font_path is None:
            out = canvas
            for x, y, text, _size, color in texts:
                cv2.putText(out, text, (x, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            return out
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for x, y, text, size, color in texts:
            font = self._font(size)
            if font is not None:
                draw.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
