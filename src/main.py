"""メインアプリケーション(設定ウィンドウ / Tk UI + 検出ワーカースレッド)."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

if not getattr(sys, "frozen", False):
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

from src.common import APP_DIR, ROOT, load_config
from src.calibration.surface_calib import (
    SurfaceCalibration,
    calibrate_from_corners,
    estimate_palm_width_at_touch,
    run_finger_touch_calibration,
    set_scale_from_measured_distance,
)
from src.camera_manager import CameraManager, CameraProfile, load_camera_profiles
from src.interaction.interaction_detector import (
    InteractionDetector,
    InteractionState,
    is_cursor_active,
)
from src.interaction.pc_controller import PCController, PynputMouse
from src.interaction.smoother import EMASmoother, ScalarEMA
from src.tracking.capture_thread import CaptureThread, open_camera_with_timeout
from src.tracking.detect_worker import DetectWorker
from src.tracking.finger_3d import Finger3DEstimator
from src.tracking.hand_roles import HandRoleTracker
from src.ui.overlay import draw_tracking_overlay
from src.ui.screen_view import ScreenView
from src.ui.settings_view import SettingsWindow, build_button_defs


def setup_estimator(calibration: SurfaceCalibration, config: dict, palm_width_m: float | None = None) -> Finger3DEstimator:
    hand_cfg = config["hand"]
    if palm_width_m is None:
        palm_width_m = hand_cfg.get("palm_width_cm", hand_cfg["palm_width_m"] * 100.0) / 100.0
    smoothing_cfg = config.get("smoothing", {})
    dist_cfg = config["distances"]
    return Finger3DEstimator(
        calibration,
        palm_width_m=palm_width_m,
        use_average_focal=True,
        width_alpha=smoothing_cfg.get("width_alpha", 0.3),
        width_filter=smoothing_cfg.get("width_filter", "median"),
        width_window=smoothing_cfg.get("width_window", 7),
        width_outlier_ratio=smoothing_cfg.get("width_outlier_ratio", 0.20),
        depth_min_m=dist_cfg.get("depth_min_cm", 5.0) / 100.0,
        depth_max_m=dist_cfg.get("depth_max_cm", 300.0) / 100.0,
        min_width_ratio=hand_cfg.get("min_width_ratio", 0.012),
    )


def setup_interaction_detector(
    config: dict,
    unit_mode: bool = False,
    plane_size_m: tuple[float, float] | None = None,
) -> InteractionDetector:
    """状態機械(距離非依存)を生成。距離はカーソル反映ゲートとドラッグ閾値の実寸換算のみに使用(design.md §8)."""
    dist_cfg = config["distances"]
    drag_start_m = config["gesture"].get("drag_start_cm", 2.5) / 100.0
    if unit_mode:
        # スケール未確定時は単位スケール距離でカーソル反映ゲートのみ運用。
        # 平面実寸が不明のためドラッグ移動量判定は無効(design.md §8)
        return InteractionDetector(
            cursor_enable_m=dist_cfg["calibration_cursor_enable_unit"],
        )
    return InteractionDetector(
        cursor_enable_m=dist_cfg["cursor_enable_cm"] / 100.0,
        drag_start_m=drag_start_m,
        plane_size_m=plane_size_m,
    )


def _plane_size_m(calibration: SurfaceCalibration) -> tuple[float, float] | None:
    """ドラッグ閾値の平面実寸換算用サイズ. スケール未確定時は None."""
    if calibration.is_ready:
        return (calibration.plane_width_m, calibration.plane_height_m)
    return None


def _get_camera_matrix(camera_profile) -> np.ndarray:
    """FOV 仮定からカメラ行列 K を構築."""
    width = camera_profile.width
    height = camera_profile.height
    fov = camera_profile.horizontal_fov_deg
    f = (width / 2.0) / np.tan(np.deg2rad(fov) / 2.0)
    return np.array([
        [f, 0.0, width / 2.0],
        [0.0, f, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


def _get_palm_width_for_estimator(calibration: SurfaceCalibration, config: dict) -> tuple[float, str]:
    """estimator に渡す palm_width_m を決定する.

    指タッチ較正で推定・保存済みの実測値(palm_width_m_est)があればそれを優先する
    (FOV仮定の誤差が吸収され、絶対深度推定の精度が上がる). なければconfig値.
    """
    hand_cfg = config["hand"]
    default_m = hand_cfg.get("palm_width_cm", hand_cfg["palm_width_m"] * 100.0) / 100.0
    est = float(getattr(calibration, "palm_width_m_est", 0.0))
    if est > 0.0:
        return est, "calibrated"
    return default_m, "config"


def heal_loaded_calibration(
    calibration: SurfaceCalibration,
    config: dict,
    calib_path: Path,
) -> SurfaceCalibration:
    """読込した較正のスケールが有効範囲外なら単位スケールへリセット(自動修復).

    異常スケール(例: 数十mの壁)が保存されると距離推定・判定が全て破綻するため、
    surface_min/max_cm の範囲外は無効とみなし、指タッチ再較正を促す.
    """
    dist_cfg = config["distances"]
    lo_m = dist_cfg["surface_min_cm"] / 100.0
    hi_m = dist_cfg["surface_max_cm"] / 100.0
    if calibration.is_ready and not (lo_m <= calibration.plane_distance_cam <= hi_m):
        print(f"WARNING: loaded calibration surface distance "
              f"{calibration.plane_distance_cam*100:.0f}cm is outside valid range "
              f"({dist_cfg['surface_min_cm']:.0f}-{dist_cfg['surface_max_cm']:.0f}cm). "
              f"Scale reset. Point near the surface and make FIST with the control hand to re-calibrate.")
        calibration.scale = 0.0
        calibration.l_px_at_touch = 0.0
        calibration._update_derived()
        calibration.save(calib_path)
    return calibration


def load_calibration(
    calib_path: Path,
    config: dict,
) -> SurfaceCalibration | None:
    """較正ファイルを読み込む. 無ければ None (判定範囲指定モードへ誘導)."""
    if not calib_path.exists():
        return None
    try:
        calibration = SurfaceCalibration.load(calib_path)
        print(f"Loaded calibration from {calib_path}")
        return heal_loaded_calibration(calibration, config, calib_path)
    except Exception as e:
        print(f"Failed to load calibration: {e}")
        return None


def try_scale_calibration(
    calibration: SurfaceCalibration,
    estimation: dict,
) -> SurfaceCalibration:
    """クリック検出時の指先推定値から実スケールを確定."""
    if estimation is None:
        return calibration
    depth_m = estimation["depth_m"]
    u_tip, v_tip = estimation["tip_image"]
    return run_finger_touch_calibration(calibration, (u_tip, v_tip), depth_m)


def _apply_touch_calibration(
    calibration: SurfaceCalibration,
    estimation: dict,
    config: dict,
) -> tuple[SurfaceCalibration, float | None]:
    """スケール較正と同時に、指タッチ時の手幅ピクセルと palm_width_m を記録・推定.

    較正結果の平面距離が surface_min/max_cm の範囲外の場合は異常とみなし、
    スケールを変更前に戻して例外を送出する(異常スケールの保存を防止).
    """
    dist_cfg = config["distances"]
    lo_m = dist_cfg["surface_min_cm"] / 100.0
    hi_m = dist_cfg["surface_max_cm"] / 100.0

    prev_scale = calibration.scale
    calibration = try_scale_calibration(calibration, estimation)
    distance_cm = calibration.plane_distance_cam * 100.0
    if not (lo_m <= calibration.plane_distance_cam <= hi_m):
        # 異常スケールを保存しないよう較正前に戻す
        calibration.scale = prev_scale
        calibration._update_derived()
        raise RuntimeError(
            f"Calibrated surface distance {distance_cm:.0f}cm is outside valid range "
            f"({dist_cfg['surface_min_cm']:.0f}-{dist_cfg['surface_max_cm']:.0f}cm). "
            f"Re-specify corners and retry."
        )
    # タッチ時の手幅ピクセルを記録（比率ベース距離推定用）
    calibration.l_px_at_touch = float(estimation["l_px"])
    estimated_palm_width = None
    try:
        u_tip, v_tip = estimation["tip_image"]
        l_px = estimation["l_px"]
        estimated_palm_width = estimate_palm_width_at_touch(
            calibration, (u_tip, v_tip), l_px
        )
        # 実測 palm_width を較正ファイルに保存(絶対深度推定の精度向上用)
        calibration.palm_width_m_est = float(estimated_palm_width)
    except Exception as e:
        print(f"Palm width estimation skipped: {e}")
    return calibration, estimated_palm_width


def main():
    config = load_config()
    profiles = load_camera_profiles(config)
    camera_index = config.get("camera_index", 0)

    camera_manager = CameraManager(profiles, camera_index)
    profile = camera_manager.current_profile

    base_calib_path = Path(config.get("calibration_path", "calibration.json"))
    calib_path = camera_manager.get_calibration_path(APP_DIR / base_calib_path)

    K = _get_camera_matrix(profile)

    model_path = ROOT / "models" / "hand_landmarker.task"
    num_hands = int(config["hand"].get("num_hands", 2))

    calibration = load_calibration(calib_path, config)

    # 実測距離が指定されていれば直接スケール設定
    measured_cm = config["distances"].get("measured_surface_distance_cm", 0.0)
    if measured_cm > 0.0 and calibration is not None and not calibration.is_ready:
        try:
            calibration = set_scale_from_measured_distance(calibration, measured_cm / 100.0)
            calibration.save(calib_path)
            print(f"Scale set from measured distance: {measured_cm}cm")
        except Exception as e:
            print(f"Failed to set scale from measured distance: {e}")

    current_palm_width_m = None
    if calibration is not None:
        current_palm_width_m, pw_source = _get_palm_width_for_estimator(calibration, config)
        if pw_source == "calibrated":
            print(f"Using estimated palm width {current_palm_width_m*100:.1f}cm from calibration")

    estimator: Finger3DEstimator | None = (
        setup_estimator(calibration, config, palm_width_m=current_palm_width_m)
        if calibration is not None else None
    )
    role_tracker = HandRoleTracker(config["gesture"])
    interaction_detector = setup_interaction_detector(
        config, unit_mode=(calibration is None or not calibration.is_ready),
        plane_size_m=_plane_size_m(calibration) if calibration is not None else None,
    )
    debug_enabled = bool(config.get("debug", False))

    cursor_smoother = EMASmoother(alpha=config["smoothing"]["cursor_alpha"])
    distance_smoother = ScalarEMA(alpha=config["smoothing"]["height_alpha"])

    win_cfg = config.get("windows", {})
    screen_win = win_cfg.get("screen", {"width": 640, "height": 360})
    screen_view = ScreenView(width=screen_win["width"], height=screen_win["height"])

    # 撮像・検出はワーカースレッドで実行する(§11.2)。
    # UI(Tk)スレッドは決してブロッキング呼び出しを行わない。
    capture = CaptureThread(
        profiles, camera_index, open_timeout_s=config.get("camera_open_timeout_s", 3.0),
        open_retry_s=config.get("camera_open_retry_s", 2.0),
    )
    capture.start()
    detect_worker = DetectWorker(model_path, num_hands)
    detect_worker.start()
    pc_controller = PCController(PynputMouse())

    operating = False            # 操作反映中
    calib_mode = calibration is None  # 4隅指定モード(起動時に較正がなければ自動で入る)
    corners: list[tuple[float, float]] = []  # 判定範囲指定モードのクリック済み隅(カメラ画素座標)
    closing = False              # ウィンドウ閉じ要求
    calibration_click_reported = False
    was_pointing = False
    last_pose_dbg = 0.0
    waiting_since: float | None = None   # 検出スナップショットが途絶えてからの経過
    worker_restarts = 0
    detect_stale_s = 2.0       # スナップショットがこれより古いと検出停止扱い
    detect_restart_s = 15.0    # 停止がこれより続いたらトラッカーを再生成する
    detect_restart_max = 5
    state = InteractionState.IDLE
    notice: str | None = None   # 一時通知メッセージ(ステータスに約5秒表示)
    notice_until = 0.0
    switching = False           # カメラ切替処理中(利用可否確認を含む)

    def _rebuild_after_calibration_change() -> None:
        """較正変更後の estimator / interaction 再生成と状態リセット."""
        nonlocal estimator, interaction_detector, current_palm_width_m
        current_palm_width_m, _ = _get_palm_width_for_estimator(calibration, config)
        estimator = setup_estimator(calibration, config, palm_width_m=current_palm_width_m)
        interaction_detector = setup_interaction_detector(
            config, unit_mode=not calibration.is_ready,
            plane_size_m=_plane_size_m(calibration),
        )
        role_tracker.reset()
        cursor_smoother.reset()
        distance_smoother.reset()
        estimator.reset()
        screen_view.reset()

    def _notify(message: str) -> None:
        """ステータスに一時的な通知を表示する."""
        nonlocal notice, notice_until
        notice = message
        notice_until = time.perf_counter() + 5.0

    def _probe_and_switch(next_index: int, target: CameraProfile) -> None:
        """切替先カメラの利用可否を確認してから切替を実行する(バックグラウンド).

        未接続カメラへの切替で動作中の撮像を止めないため、切替先が開けることを
        確認してから実際の切替(UIスレッド)に進む(§11 カメラ切替).
        """
        nonlocal switching
        try:
            cap, error = open_camera_with_timeout(
                target, config.get("camera_open_timeout_s", 3.0),
            )
            if cap is None:
                _notify(f"切替先カメラを利用できません: {error}")
                switching = False
                return
            cap.release()
            # 撮像スレッドの停止を伴う切替はUIスレッドで行う
            window.after(0, lambda: _finish_switch(next_index))
        except Exception as e:  # noqa: BLE001
            _notify(f"カメラ切替に失敗しました: {e}")
            switching = False

    def _request_camera_switch() -> None:
        """カメラ切替要求. 切替先の利用可否確認から開始する."""
        nonlocal switching
        if switching:
            return
        next_index = (camera_manager.index + 1) % len(profiles)
        if next_index == camera_manager.index:
            _notify("切り替え先のカメラがありません")
            return
        switching = True
        threading.Thread(
            target=_probe_and_switch, args=(next_index, profiles[next_index]),
            daemon=True, name="camera-probe",
        ).start()

    def _finish_switch(next_index: int) -> None:
        """利用可能確認済みの切替先へ実際に切り替える(UIスレッド)."""
        nonlocal switching
        switching = False
        _do_switch(next_index)

    def _do_switch(next_index: int) -> None:
        """カメラを切替. 較正・推定器を切替先用に再構築する."""
        nonlocal capture, detect_worker, calib_path, profile, K, calibration, calib_mode
        camera_manager.switch_to(next_index)
        capture.stop()
        detect_worker.stop()
        capture = CaptureThread(
            profiles, camera_manager.index,
            open_timeout_s=config.get("camera_open_timeout_s", 3.0),
            open_retry_s=config.get("camera_open_retry_s", 2.0),
        )
        capture.start()
        detect_worker = DetectWorker(model_path, num_hands)
        detect_worker.start()
        calib_path = camera_manager.get_calibration_path(APP_DIR / base_calib_path)
        profile = camera_manager.current_profile
        K = _get_camera_matrix(profile)
        print(f"Switched to camera {profile.camera_id} ({profile.name})")
        calibration = load_calibration(calib_path, config)
        corners.clear()
        calib_mode = calibration is None
        if calibration is not None:
            _rebuild_after_calibration_change()
        else:
            role_tracker.reset()
            cursor_smoother.reset()
            distance_smoother.reset()
            screen_view.reset()

    def _start_operation() -> None:
        nonlocal operating
        operating = True
        print("Operation started: pointing/click are reflected to the PC.")
        window.minimize()

    def _stop_operation() -> None:
        nonlocal operating
        if not operating:
            return
        operating = False
        pc_controller.stop()
        print("Operation stopped.")

    def dispatch(button_id: str) -> None:
        """ボタン入力を処理する(Tkスレッドから呼ばれる)."""
        nonlocal operating, calib_mode, calibration
        if button_id == "start_stop":
            snap = capture.snapshot
            if operating:
                _stop_operation()
            elif calibration is not None and snap is not None and snap.camera_ready:
                _start_operation()
        elif button_id == "calib" and not operating:
            calib_mode = True
            corners.clear()
        elif button_id == "calib_confirm":
            if len(corners) == 4:
                try:
                    new_calib = calibrate_from_corners(np.array(corners, dtype=np.float32), K)
                    new_calib.save(calib_path)
                    print(f"Saved corner calibration to {calib_path}")
                    calibration = new_calib
                    _rebuild_after_calibration_change()
                    corners.clear()
                    calib_mode = False
                except Exception as e:
                    print(f"Corner calibration failed: {e}")
        elif button_id == "calib_clear":
            corners.clear()
        elif button_id == "calib_cancel":
            corners.clear()
            # 較正が無い状態では指定モードから出られない(操作開始に必要なため)
            calib_mode = calibration is None
        elif button_id == "camera" and not operating:
            _stop_operation()
            _request_camera_switch()

    def on_camera_click(u: float, v: float) -> None:
        """判定範囲指定モード中のカメラ映像クリック(Tkスレッド)."""
        if calib_mode and len(corners) < 4:
            corners.append((u, v))

    def on_close() -> None:
        nonlocal closing
        closing = True

    window = SettingsWindow(
        camera_size=(profile.width, profile.height),
        screen_size=(screen_win["width"], screen_win["height"]),
        on_button=dispatch,
        on_camera_click=on_camera_click,
        on_close=on_close,
    )

    def build_status_lines(ctrl_label: str, stalled: bool) -> list[str]:
        nonlocal notice
        if notice is not None and time.perf_counter() >= notice_until:
            notice = None
        lines: list[str] = [
            f"操作: {'実行中' if operating else '停止中'}",
            f"判定: {state.name}  ctrl={ctrl_label}",
        ]
        if notice is not None:
            lines.append(notice)
        if stalled:
            lines.append("検出が停止しています(カメラ/推論の応答待ち)")
        if calib_mode:
            lines.append(f"判定範囲の4隅を順にクリック ({len(corners)}/4)")
        elif calibration is None:
            lines.append("判定範囲が未設定です。「判定範囲指定」で4隅を指定してください")
        elif not calibration.is_ready:
            lines.append("スケール未較正: 平面に近づき、コントロールハンドでグー(クリック)すると自動較正されます")
        else:
            lines.append(f"スケール較正済み (平面距離 {calibration.plane_distance_cam*100:.0f}cm)")
        lines.append(f"カメラ: {profile.name}")
        lines.append("操作方法: グー=押下 / パー=解放 / 握ったまま移動=ドラッグ")
        return lines

    print(f"Start with camera {profile.camera_id} ({profile.name})")
    print("Two-hand control: POINT with one hand, OPEN palm with the other (control hand)")
    print("       CLICK = make FIST with the control hand (release: OPEN palm)")
    print("       DRAG = keep FIST and move the pointing hand")
    if calibration is None:
        print("No calibration found. Specify 4 corners with the [判定範囲指定] button.")

    def _tick_body() -> int:
        """1フレーム分のUI更新処理. 次回ティックまでのmsを返す."""
        nonlocal state, calibration_click_reported, was_pointing, last_pose_dbg, waiting_since, worker_restarts
        nonlocal calib_mode, detect_worker, calibration
        now = time.perf_counter()
        fsnap = capture.snapshot
        if fsnap is None or not fsnap.camera_ready:
            # カメラ初期化中/エラー: 黒いカメラ領域で待機(UIスレッドはブロックしない)
            message = fsnap.error if fsnap is not None and fsnap.error else "カメラを初期化中..."
            black = np.zeros((2, 2, 3), dtype=np.uint8)
            window.update_camera(black, None)
            window.update_screen(screen_view.render(None, state, 0.0))
            window.set_status([message])
            window.set_buttons(build_button_defs(operating, calib_mode, len(corners), can_start=False))
            return 50

        frame = fsnap.frame
        detect_worker.submit(frame)

        snap = detect_worker.snapshot
        waiting = snap is None or (now - snap.stamp) > detect_stale_s
        if waiting:
            if waiting_since is None:
                waiting_since = now
            elif now - waiting_since > detect_restart_s and worker_restarts < detect_restart_max:
                # 検出が長時間ブロック: トラッカーを再生成する。
                # ブロック中のスレッドは放棄されるが、カメラは撮像スレッド内のため競合しない(§11.2)
                print("Detection stalled; restarting the detector...")
                detect_worker.stop()
                detect_worker = DetectWorker(model_path, num_hands)
                detect_worker.start()
                worker_restarts += 1
                waiting_since = None
                snap = None
        else:
            waiting_since = None

        if waiting:
            # 検出結果なし: 前提喪失として扱い、PC反映を停止する。
            # 初回モデル読込中は現在のカメラ映像、停止中は最後の検出フレームを表示する。
            state = interaction_detector.update(
                None, control_lost=True, pointing_present=False, cursor_norm=None,
            )
            display_frame = frame if snap is None else snap.frame
            cv_view = draw_tracking_overlay(
                display_frame, calibration, [], None, state, None, 0.0,
                profile_name=profile.name,
            )
            camera_view = cv_view
            screen_canvas = screen_view.render(None, state, 0.0)
            ctrl_label = "NONE"
            stalled = snap is not None
            # 検出停止中はPC反映を停止(押しっぱなし暴発防止)
            pc_controller.update(state, None, reflect=False)
        else:
            fps = snap.fps
            hands, hands_world = snap.hands, snap.hands_world

            roles = role_tracker.update(hands, hands_world)
            pointing_present = roles.pointing_landmarks is not None
            estimation = None
            cursor_norm = None
            distance_plane = None
            cursor_enabled = False

            # ポインティングハンドの再検出時は平滑化値をリセット(古い位置へのグライド防止)
            if pointing_present and not was_pointing:
                cursor_smoother.reset()
                distance_smoother.reset()
            was_pointing = pointing_present

            if calibration is not None and pointing_present:
                # 深度推定・距離・カーソルはすべてポインティングハンド基準(§2)
                estimation = estimator.estimate(roles.pointing_landmarks, profile.width, profile.height)
                if estimation is not None:
                    smoothed_cursor = cursor_smoother.update(estimation["cursor_norm"])
                    cursor_norm = (float(smoothed_cursor[0]), float(smoothed_cursor[1]))
                    distance_plane = distance_smoother.update(estimation["distance_plane_m"])
                    # カーソル反映ゲート。判定自体は距離非依存。
                    cursor_enabled = interaction_detector.is_cursor_enabled(distance_plane)

            # コントロールハンドのポーズで状態更新。グー確定時にポインティングハンドが
            # 映っていない場合はクリック不成立(§7.3)。
            state = interaction_detector.update(
                roles.control_pose,
                control_lost=roles.control_lost,
                control_reset=roles.control_reset,
                pointing_present=pointing_present,
                cursor_norm=cursor_norm,
            )

            # 診断出力(debug): 秒1回、各手のmedian後直線性と状態をコンソールへ出力する(§7.1)。
            if debug_enabled and now - last_pose_dbg >= 1.0:
                last_pose_dbg = now

                def fmt_metrics(m: dict[str, float] | None) -> str:
                    if not m:
                        return "idx=-- mid=-- rng=-- pnk=--"
                    return (f"idx={m['index']:.2f} mid={m['middle']:.2f} "
                            f"rng={m['ring']:.2f} pnk={m['pinky']:.2f}")
                ctrl_name = roles.control_pose.name if roles.control_pose is not None else "NONE"
                print(f"POSEDBG state={state.name} ctrl_pose={ctrl_name} "
                      f"pointing[{fmt_metrics(roles.pointing_metrics)}] "
                      f"ctrl[{fmt_metrics(roles.control_metrics)}]", flush=True)

            # 実スケール未確定時はクリック判定成立+指先近接で自動較正(§5.2-A)。
            # クリック1回につき1回だけ、成立瞬間の平滑化距離でスナップショット判定する。
            if calibration is not None and not calibration.is_ready and state == InteractionState.CLICK:
                if not calibration_click_reported:
                    calibration_click_reported = True
                    proximity_unit = config["distances"].get("calibration_touch_proximity_unit", 0.08)
                    if distance_plane is not None and distance_plane <= proximity_unit:
                        try:
                            calibration, _ = _apply_touch_calibration(calibration, estimation, config)
                            calibration.save(calib_path)
                            _rebuild_after_calibration_change()
                            print(f"Auto scale calibrated: surface distance={calibration.plane_distance_cam*100:.1f}cm "
                                  f"size={calibration.plane_width_m*100:.1f}x{calibration.plane_height_m*100:.1f}cm")
                        except Exception as e:
                            print(f"Scale calibration failed: {e}")
                    else:
                        print("Click ignored for calibration: not close enough to the surface. "
                              "Move closer and click again.")
            elif state != InteractionState.CLICK:
                # クリック解除で次回の較正を再有効化
                calibration_click_reported = False

            detected_hands = []
            for lm in hands:
                if roles.pointing_landmarks is not None and lm is roles.pointing_landmarks:
                    label = "POINT"
                elif roles.control_landmarks is not None and lm is roles.control_landmarks:
                    label = "CONTROL"
                else:
                    label = ""
                detected_hands.append((lm, label))
            ctrl_label = (
                roles.control_pose.name if roles.control_pose is not None else "NONE"
            )
            camera_view = draw_tracking_overlay(
                snap.frame, calibration, detected_hands, estimation, state,
                roles.control_pose, fps,
                profile_name=profile.name,
                debug_metrics={
                    "pointing": roles.pointing_metrics,
                    "control": roles.control_metrics,
                } if debug_enabled else None,
            )

            # カーソル表示: ARMED/CLICK/DRAG は距離に係わらず常時表示、IDLE は
            # 距離ゲート準拠(§8)。
            active = is_cursor_active(state)
            render_cursor = cursor_norm if (active or cursor_enabled) else None
            screen_canvas = screen_view.render(render_cursor, state, fps, ctrl_label)
            stalled = False

            # PC操作反映: ARMED/CLICK/DRAG は距離に係わらずカーソルを追従させ、
            # IDLE では反映しない(§8)。
            pc_controller.update(
                state, cursor_norm,
                reflect=operating and active,
            )

        window.update_camera(camera_view, corners if calib_mode else None)
        window.update_screen(screen_canvas)
        window.set_status(build_status_lines(ctrl_label, stalled))
        window.set_buttons(build_button_defs(
            operating, calib_mode, len(corners),
            can_start=(calibration is not None and fsnap is not None and fsnap.camera_ready),
        ))
        return 10

    def tick() -> None:
        """UI更新チェーン. ティック内の例外でチェーンが止まらないようにする."""
        if closing:
            return
        try:
            delay = _tick_body()
        except Exception:
            # ティック内の例外でUI更新チェーンが止まらないようにする
            import traceback
            traceback.print_exc()
            delay = 10
        if closing:
            return
        window.after(delay, tick)

    window.after(10, tick)
    window.run()  # Tk メインループ(ウィンドウが閉じられるまで)

    _stop_operation()
    detect_worker.stop()
    capture.stop()
    camera_manager.release()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        err = traceback.format_exc()
        print(err)
        try:
            (APP_DIR / "error_log.txt").write_text(err, encoding="utf-8")
        except Exception:
            pass
        raise
