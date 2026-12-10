"""設定ウィンドウUI(SettingsView)の単体テスト."""
from __future__ import annotations

import numpy as np
import pytest

from src.ui.settings_view import (
    BAR_AREA,
    CAMERA_AREA,
    SCREEN_AREA,
    Button,
    SettingsView,
)


@pytest.fixture
def view() -> SettingsView:
    return SettingsView(camera_size=(1280, 720), screen_size=(640, 360))


def test_layout_dimensions():
    """ウィンドウ全体にカメラ領域・画面領域・ボタンバーが収まる."""
    ax, ay, aw, ah = CAMERA_AREA
    sx, sy, sw, sh = SCREEN_AREA
    bx, by, bw, bh = BAR_AREA
    assert CAMERA_AREA[3] == 531
    assert ay == 8 and ax == 8
    assert ax + aw + 8 == sx          # カメラ領域の右隣が画面領域
    assert by == ay + ah + 8          # ボタンバーはカメラ領域の直下
    assert bx + bw == 1280 - 8        # バーはウィンドウ幅に収まる


def test_to_camera_coords_roundtrip(view: SettingsView):
    """ウィンドウ座標 -> カメラ座標 -> ウィンドウ座標の往復が一致する."""
    dx, dy = view.to_display_coords(640, 360)  # 画面中央
    u, v = view.to_camera_coords(dx, dy)
    assert u == pytest.approx(640, abs=1.0)
    assert v == pytest.approx(360, abs=1.0)


def test_to_camera_coords_outside_is_none(view: SettingsView):
    """カメラ映像領域外のクリックは None (隅指定に使われない)."""
    assert view.to_camera_coords(2, 2) is None
    assert view.to_camera_coords(view.width - 2, view.height - 2) is None


def test_hit_test_returns_enabled_button(view: SettingsView):
    """有効ボタンのみヒットする."""
    btn = Button("b1", "テスト", (10, 10, 100, 40))
    other = Button("b2", "無効", (200, 10, 100, 40), enabled=False)
    assert SettingsView.hit_test(50, 30, [btn, other]) is btn
    assert SettingsView.hit_test(250, 30, [btn, other]) is None
    assert SettingsView.hit_test(500, 30, [btn, other]) is None


def test_button_contains():
    btn = Button("b", "x", (5, 5, 20, 10))
    assert btn.contains(5, 5)
    assert btn.contains(24, 14)
    assert not btn.contains(25, 15)
    assert not btn.contains(4, 5)


def test_render_produces_canvas(view: SettingsView):
    """レンダリングが指定サイズのキャンバスを返す(変換異常がないか)."""
    camera = np.zeros((720, 1280, 3), dtype=np.uint8)
    screen = np.zeros((360, 640, 3), dtype=np.uint8)
    buttons = [Button("b", "開始", (8, BAR_AREA[1] + 10, 120, 44))]
    canvas = view.render(camera, screen, status_lines=[("状態: 停止中", (0, 200, 0))],
                         buttons=buttons, corner_points=[(100.0, 100.0)])
    assert canvas.shape == (view.height, view.width, 3)


def test_corner_points_drawn_inside_camera_area(view: SettingsView):
    """隅マーカーはカメラ表示領域内に描画される."""
    camera = np.zeros((720, 1280, 3), dtype=np.uint8)
    screen = np.zeros((360, 640, 3), dtype=np.uint8)
    canvas = view.render(camera, screen, corner_points=[(0.0, 0.0), (1280.0, 720.0)])
    dx, dy = view.to_display_coords(0.0, 0.0)
    ax, ay, _, _ = CAMERA_AREA
    assert ax <= dx < ax + CAMERA_AREA[2]
    assert ay <= dy < ay + CAMERA_AREA[3]
    # 描画が行われている(座標近傍に赤マーカーがある)
    region = canvas[max(0, dy - 6):dy + 7, max(0, dx - 6):dx + 7]
    assert (region[:, :, 2] > 200).any()
