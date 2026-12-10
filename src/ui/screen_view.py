"""仮想平面ビュー."""
from __future__ import annotations

import collections

import cv2
import numpy as np

from src.interaction.interaction_detector import InteractionState


class ScreenView:
    """平面を描画し、カーソル・クリック・ドラッグを可視化."""

    def __init__(self, width: int = 640, height: int = 360):
        self.width = width
        self.height = height
        self._ripples: collections.deque = collections.deque()
        self._ripple_id = 0
        self._drag_trail: list[tuple[int, int]] = []
        self._last_state = InteractionState.IDLE

    def _norm_to_pixel(self, nx: float, ny: float) -> tuple[int, int]:
        px = int(np.clip(nx, 0.0, 1.0) * (self.width - 1))
        py = int(np.clip(ny, 0.0, 1.0) * (self.height - 1))
        return px, py

    def render(
        self,
        cursor_norm: tuple[float, float] | None,
        state: InteractionState,
        distance_plane_m: float | None,
        fps: float,
        mode_label: str = "",
        control_label: str = "",
    ) -> np.ndarray:
        """平面ビュー画像を生成.

        cursor_norm はポインティングハンド基準。ポインティング不在中は None となり、
        クリック判定キープ中(CLICK/DRAG)は軌跡の追記のみ停止する(§7.3)。
        """
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        margin = 10
        cv2.rectangle(canvas, (margin, margin), (self.width - margin, self.height - margin), (80, 80, 80), 2)

        if cursor_norm is not None:
            px, py = self._norm_to_pixel(*cursor_norm)
            is_click = state in (InteractionState.CLICK, InteractionState.DRAG)
            color = (0, 0, 255) if is_click else (0, 255, 255)

            if not is_click and distance_plane_m is not None:
                shadow_offset = int(np.clip(distance_plane_m * 500, 5, 60))
                cv2.circle(canvas, (px + shadow_offset, py + shadow_offset), 10, (40, 40, 40), -1)

            cv2.circle(canvas, (px, py), 10, color, -1)
            cv2.circle(canvas, (px, py), 14, color, 2)

            if state == InteractionState.CLICK and self._last_state != InteractionState.CLICK:
                # クリック成立(グー確定)時に1回だけ波紋を出す
                self._ripples.append((self._ripple_id, px, py, 0))
                self._ripple_id += 1
                self._drag_trail = [(px, py)]
            elif state == InteractionState.DRAG:
                self._drag_trail.append((px, py))
                self._drag_trail = self._drag_trail[-30:]
        self._last_state = state

        # 波紋エフェクト
        new_ripples = []
        for rid, x, y, r in self._ripples:
            alpha = max(0.0, 1.0 - r / 80.0)
            if alpha > 0.0:
                c = (0, 0, int(255 * alpha))
                cv2.circle(canvas, (x, y), r, c, 2)
                new_ripples.append((rid, x, y, r + 4))
        self._ripples = collections.deque(new_ripples[-10:])

        # ドラッグ軌跡
        if len(self._drag_trail) >= 2:
            pts = np.array(self._drag_trail, np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], False, (0, 100, 255), 2)

        state_text = state.name
        d_text = f"d_plane={distance_plane_m*100:.1f}cm" if distance_plane_m is not None else "d_plane=--"
        title = f"{mode_label} | " if mode_label else ""
        ctrl_text = f" | ctrl={control_label}" if control_label else ""
        cv2.putText(canvas, f"{title}{state_text} | {d_text}{ctrl_text}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if cursor_norm is not None:
            cv2.putText(canvas, f"x={cursor_norm[0]:.3f} y={cursor_norm[1]:.3f}", (15, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(canvas, f"FPS {fps:.1f}", (self.width - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return canvas

    def reset(self):
        self._ripples.clear()
        self._ripple_id = 0
        self._drag_trail.clear()
        self._last_state = InteractionState.IDLE
