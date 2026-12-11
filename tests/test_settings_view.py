"""設定ウィンドウUI(SettingsWindow)の単体テスト(Tk非依存の純粋ロジック)."""
from __future__ import annotations

import pytest

from src.ui.settings_view import (
    CAMERA_AREA,
    SCREEN_AREA,
    BAR_AREA,
    WINDOW_WIDTH,
    WINDOW_HEIGHT,
    MIN_WINDOW_SIZE,
    CameraMapper,
    build_button_defs,
    compute_areas,
)


@pytest.fixture
def mapper() -> CameraMapper:
    return CameraMapper(CAMERA_AREA[2], CAMERA_AREA[3], 1280, 720)


def test_layout_dimensions():
    """カメラ領域・画面領域・ボタンバーがウィンドウ内に収まる."""
    ax, ay, aw, ah = CAMERA_AREA
    sx, sy, sw, sh = SCREEN_AREA
    bx, by, bw, bh = BAR_AREA
    assert ay == 8 and ax == 8
    assert ax + aw + 8 == sx          # カメラ領域の右隣が画面領域
    assert by == ay + ah + 8          # ボタンバーはカメラ領域の直下
    assert bx + bw == WINDOW_WIDTH - 8


def test_compute_areas_default_matches_constants():
    """既定サイズでは compute_areas が既定レイアウト定数と一致する."""
    cam, scr, bar = compute_areas(WINDOW_WIDTH, WINDOW_HEIGHT)
    assert cam == CAMERA_AREA
    assert scr == SCREEN_AREA
    assert bar == BAR_AREA


def test_compute_areas_min_size_fits():
    """最小サイズでも各領域が正の寸法でウィンドウ内に収まる(リサイズ対応)."""
    win_w, win_h = MIN_WINDOW_SIZE
    cam, scr, bar = compute_areas(win_w, win_h)
    assert cam[2] >= 1 and cam[3] >= 1
    assert scr[2] >= 1 and scr[3] >= 1
    assert cam[0] + cam[2] <= win_w
    assert scr[0] + scr[2] <= win_w
    assert bar[1] + bar[3] + 8 <= win_h


def test_camera_mapper_roundtrip(mapper: CameraMapper):
    """ウィジェット座標 -> カメラ座標 -> ウィジェット座標の往復が一致する."""
    dx, dy = mapper.to_display(640, 360)
    u, v = mapper.to_camera(dx, dy)
    assert u == pytest.approx(640, abs=1.0)
    assert v == pytest.approx(360, abs=1.0)


def test_camera_mapper_outside_is_none(mapper: CameraMapper):
    """カメラ映像領域外のクリックは None (隅指定に使われない)."""
    assert mapper.to_camera(-1, 100) is None
    assert mapper.to_camera(100, -1) is None


def test_camera_mapper_letterbox_area_is_none():
    """アスペクト比が異なり余白が生じる場合、余白クリックは None."""
    letter = CameraMapper(944, 531, 640, 480)  # 4:3 -> 左右に余白
    assert letter.to_camera(10, 10) is None          # 左余白
    assert letter.to_camera(letter.dx + 10, 10) is not None  # 映像領域内


def test_button_defs_normal_mode():
    """通常モード: 判定範囲指定/操作開始/カメラ切替の3ボタン."""
    defs = build_button_defs(operating=False, calib_mode=False, corners_len=0, can_start=True)
    assert [d.id for d in defs] == ["calib", "start_stop", "camera"]
    assert defs[0].enabled and defs[1].enabled and defs[2].enabled
    assert defs[1].label == "操作開始"
    assert defs[1].danger is False


def test_button_defs_operating():
    """操作中: 判定範囲指定・カメラ切替が無効、操作停止(赤)に変わる."""
    defs = build_button_defs(operating=True, calib_mode=False, corners_len=0, can_start=True)
    assert defs[0].enabled is False
    assert defs[1].enabled is True
    assert defs[1].label == "操作停止"
    assert defs[1].danger is True
    assert defs[2].enabled is False


def test_button_defs_calib_mode():
    """4隅指定モード: 確定/クリア/キャンセル/カメラ切替に切り替わり、4点未満は確定不可."""
    defs = build_button_defs(operating=False, calib_mode=True, corners_len=2, can_start=True)
    assert [d.id for d in defs] == [
        "calib_confirm", "calib_clear", "calib_cancel", "camera",
    ]
    assert defs[0].enabled is False
    assert defs[3].enabled is True
    defs = build_button_defs(operating=False, calib_mode=True, corners_len=4, can_start=True)
    assert defs[0].enabled is True


def test_button_defs_start_disabled_without_camera():
    """カメラ未準備(スナップショット無し)では操作開始を無効化."""
    defs = build_button_defs(operating=False, calib_mode=False, corners_len=0, can_start=False)
    assert defs[1].enabled is False
