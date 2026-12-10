"""設定ウィンドウUI (Tkinter版, design.md §9).

OpenCV HighGUI の代わりに Tk を使用する。理由:
- ウィンドウがプロセス内で完結し、別プロセス(host)やブローカーが関与しない
- 最小化(iconify)・終了(X ボタン)・日本語表示がネイティブに扱える
- 実ボタン・実座標系のためマウス処理の再入問題がない

UI更新はすべてメイン(Tk)スレッドで行う。撮像・検出はワーカースレッドが
スナップショットを公開し、after() ドリブンのティックで消費する(§11.2).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk

WINDOW_TITLE = "SORAYUBI Settings"

MARGIN = 8
BAR_HEIGHT = 64
WINDOW_WIDTH = 1280
RIGHT_COL_WIDTH = 312

CAMERA_AREA = (MARGIN, MARGIN, WINDOW_WIDTH - RIGHT_COL_WIDTH - 3 * MARGIN, 531)
SCREEN_AREA = (WINDOW_WIDTH - RIGHT_COL_WIDTH - MARGIN, MARGIN, RIGHT_COL_WIDTH, 175)
BAR_AREA = (MARGIN, MARGIN + CAMERA_AREA[3] + MARGIN, WINDOW_WIDTH - 2 * MARGIN, BAR_HEIGHT)
WINDOW_HEIGHT = BAR_AREA[1] + BAR_HEIGHT + MARGIN


class CameraMapper:
    """カメラ映像のアスペクト比維持配置と座標変換(純粋計算・テスト可能)."""

    def __init__(self, area_w: int, area_h: int, cam_w: int, cam_h: int):
        self.area_w = area_w
        self.area_h = area_h
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.scale = min(area_w / cam_w, area_h / cam_h)
        self.dw = int(cam_w * self.scale)
        self.dh = int(cam_h * self.scale)
        self.dx = (area_w - self.dw) // 2
        self.dy = (area_h - self.dh) // 2

    def to_camera(self, mx: int, my: int) -> tuple[float, float] | None:
        """ウィジェット座標 -> カメラ映像の元解像度座標. 映像領域外は None."""
        if not (self.dx <= mx < self.dx + self.dw):
            return None
        if not (self.dy <= my < self.dy + self.dh):
            return None
        return ((mx - self.dx) / self.scale, (my - self.dy) / self.scale)

    def to_display(self, u: float, v: float) -> tuple[float, float]:
        """カメラ映像の元解像度座標 -> ウィジェット座標."""
        return (self.dx + u * self.scale, self.dy + v * self.scale)


@dataclass
class ButtonDef:
    """ボタンの状態定義(描画は Tk 側が行う)."""

    id: str
    label: str
    enabled: bool = True
    danger: bool = False   # 操作停止(赤)スタイル


def build_button_defs(
    operating: bool,
    calib_mode: bool,
    corners_len: int,
    can_start: bool,
) -> list[ButtonDef]:
    """現在の状態に応じたボタン列を返す(純粋関数・テスト可能)."""
    if calib_mode:
        return [
            ButtonDef("calib_confirm", "確定", enabled=corners_len == 4),
            ButtonDef("calib_clear", "クリア"),
            ButtonDef("calib_cancel", "キャンセル"),
        ]
    return [
        ButtonDef("calib", "判定範囲指定", enabled=not operating),
        ButtonDef("start_stop", "操作停止" if operating else "操作開始",
                  enabled=operating or can_start, danger=operating),
        ButtonDef("camera", "カメラ切替", enabled=not operating),
    ]


class SettingsWindow:
    """設定ウィンドウ(カメラ映像+判定範囲、ポインティング位置、ボタン列)."""

    def __init__(
        self,
        camera_size: tuple[int, int],
        screen_size: tuple[int, int],
        on_button,
        on_camera_click,
        on_close,
    ):
        self.on_button = on_button            # (button_id) -> None
        self.on_camera_click = on_camera_click  # (u, v) -> None (カメラ座標)
        self.on_close = on_close

        self.mapper = CameraMapper(CAMERA_AREA[2], CAMERA_AREA[3], camera_size[0], camera_size[1])
        self._photo_cam: ImageTk.PhotoImage | None = None
        self._photo_screen: ImageTk.PhotoImage | None = None
        self._last_button_key: tuple | None = None

        self.root = tk.Tk()
        self.root.title(WINDOW_TITLE)
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.root.resizable(False, False)
        self.root.configure(bg="#1c1c1c")
        self.root.protocol("WM_DELETE_WINDOW", on_close)

        ax, ay, aw, ah = CAMERA_AREA
        self.camera_canvas = tk.Canvas(self.root, width=aw, height=ah,
                                       bg="#0a0a0a", highlightthickness=1,
                                       highlightbackground="#5a5a5a")
        self.camera_canvas.place(x=ax, y=ay)
        self.camera_canvas.bind("<Button-1>", self._on_camera_click)

        sx, sy, sw, sh = SCREEN_AREA
        self.screen_canvas = tk.Canvas(self.root, width=sw, height=sh,
                                       bg="#000000", highlightthickness=1,
                                       highlightbackground="#5a5a5a")
        self.screen_canvas.place(x=sx, y=sy)

        self.status_label = tk.Label(
            self.root, text="", anchor="nw", justify="left", fg="#e6e6e6",
            bg="#1c1c1c", font=("Meiryo UI", 10), wraplength=RIGHT_COL_WIDTH - 12)
        self.status_label.place(x=sx + 6, y=sy + sh + 8)

        bx, by, bw, bh = BAR_AREA
        self.button_frame = tk.Frame(self.root, bg="#1c1c1c")
        self.button_frame.place(x=bx, y=by + 8)
        self.buttons: dict[str, tk.Button] = {}
        self.root.focus_force()

    # ---- 入力 ----

    def _on_camera_click(self, event) -> None:
        uv = self.mapper.to_camera(event.x, event.y)
        if uv is not None:
            self.on_camera_click(uv[0], uv[1])

    # ---- 更新 ----

    def update_camera(self, frame_bgr: np.ndarray, corner_points: list[tuple[float, float]] | None = None) -> None:
        """カメラ映像(重畳済みBGR)を表示する. corner_points はカメラ画素座標."""
        disp = cv2.resize(frame_bgr, (self.mapper.dw, self.mapper.dh))
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self._photo_cam = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.camera_canvas.delete("all")
        self.camera_canvas.create_image(self.mapper.dx, self.mapper.dy,
                                        image=self._photo_cam, anchor="nw")
        if corner_points:
            pts = [self.mapper.to_display(u, v) for u, v in corner_points]
            for i, (px, py) in enumerate(pts):
                self.camera_canvas.create_oval(px - 6, py - 6, px + 6, py + 6,
                                               fill="#ff0000", outline="")
                self.camera_canvas.create_text(px + 8, py - 12, text=str(i + 1),
                                               fill="yellow", font=("Meiryo UI", 9, "bold"))
            if len(pts) >= 2:
                flat = [c for p in pts for c in p]
                if len(pts) == 4:
                    # 4点そろったら閉じた四辺形でプレビュー表示
                    self.camera_canvas.create_polygon(*flat, fill="",
                                                      outline="lime", width=2)
                else:
                    self.camera_canvas.create_line(*flat, fill="lime", width=2)

    def update_screen(self, screen_bgr: np.ndarray) -> None:
        sx, sy, sw, sh = SCREEN_AREA
        disp = cv2.resize(screen_bgr, (sw, sh))
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self._photo_screen = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.screen_canvas.delete("all")
        self.screen_canvas.create_image(0, 0, image=self._photo_screen, anchor="nw")

    def set_status(self, lines: list[str]) -> None:
        self.status_label.config(text="\n".join(lines))

    def set_buttons(self, defs: list[ButtonDef]) -> None:
        key = tuple((d.id, d.label, d.enabled) for d in defs)
        if key == self._last_button_key:
            return
        self._last_button_key = key
        for btn in self.buttons.values():
            btn.destroy()
        self.buttons.clear()
        for i, d in enumerate(defs):
            fg = "white"
            bg = "#c00000" if d.danger else "#009600"
            if not d.enabled:
                fg = "#828282"
                bg = "#2d2d2d"
            btn = tk.Button(self.button_frame, text=d.label, state="normal" if d.enabled else "disabled",
                            command=lambda bid=d.id: self.on_button(bid),
                            fg=fg, bg=bg, activebackground=bg, activeforeground=fg,
                            font=("Meiryo UI", 11, "bold"), width=11, relief="raised", bd=1)
            btn.grid(row=0, column=i, padx=(0 if i == 0 else 10), pady=6, ipady=6)

    def minimize(self) -> None:
        """ウィンドウを最小化する(操作開始時)."""
        self.root.iconify()

    def after(self, ms: int, fn) -> None:
        self.root.after(ms, fn)

    def run(self) -> None:
        self.root.mainloop()

    def close(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass
