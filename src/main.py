"""メインアプリケーション."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.surface_calib import (
    SurfaceCalibration,
    build_virtual_plane_calibration,
    run_full_calibration,
    run_finger_touch_calibration,
    set_scale_from_measured_distance,
    estimate_palm_width_at_touch,
)
from src.calibration.virtual_plane import (
    clear_touch_reference,
    load_saved_distance_cm,
    load_touch_reference,
    save_distance_cm,
)
from src.camera_manager import CameraManager, load_camera_profiles
from src.common import load_config
from src.interaction.interaction_detector import InteractionDetector, InteractionState
from src.interaction.smoother import EMASmoother, ScalarEMA
from src.tracking.finger_3d import Finger3DEstimator
from src.tracking.hand_roles import HandRoleTracker
from src.tracking.hand_tracker import HandTracker
from src.tracking.pose_gesture import HandPose
from src.ui.overlay import draw_side_view, draw_tracking_overlay
from src.ui.screen_view import ScreenView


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
    virtual_mode: bool = False,
    plane_size_m: tuple[float, float] | None = None,
) -> InteractionDetector:
    """状態機械(距離非依存)を生成。距離はカーソル表示ゲートとドラッグ閾値の実寸換算のみに使用(design.md §8)."""
    dist_cfg = config["distances"]
    drag_start_m = config["gesture"].get("drag_start_cm", 2.5) / 100.0
    if virtual_mode:
        virtual_cfg = config.get("virtual_plane", {})
        # 仮想平面モードは「カメラ→平面→手」。しきい値は「平面の奥側の距離」
        # として解釈される(far_side=True で符号を反転しゲートのみ共通化)。
        return InteractionDetector(
            cursor_enable_m=virtual_cfg.get("cursor_enable_cm", dist_cfg["cursor_enable_cm"]) / 100.0,
            far_side=True,
            drag_start_m=drag_start_m,
            plane_size_m=plane_size_m,
        )
    if unit_mode:
        # スケール未確定時は単位スケール距離でカーソル表示ゲートのみ運用。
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


def _is_arrow_key(key_raw: int, direction: str) -> bool:
    """waitKey の生の戻り値が上下方向キーかを判定 (Windows/Linux両対応)."""
    codes = {
        "up": (2490368, 0x260000, 65362),
        "down": (2621440, 0x270000, 65364),
    }[direction]
    if key_raw in codes:
        return True
    # Windows: 拡張キーは低8ビットが0で上位ビットに仮想キーコードが入る場合がある
    if (key_raw & 0xFF) == 0:
        vk = (key_raw >> 16) & 0xFFFF
        return vk == (0x26 if direction == "up" else 0x27)
    return False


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


def run_manual_calibration(
    cap: cv2.VideoCapture,
    camera_profile,
    K: np.ndarray,
) -> SurfaceCalibration:
    """手動4隅指定で平面領域を設定."""
    print("Manual surface calibration: click 4 corners (TL, TR, BR, BL)")
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Failed to capture frame for calibration")
    return run_full_calibration(frame, K=K)


def load_or_init_calibration(
    cap: cv2.VideoCapture,
    config: dict,
    calib_path: Path,
    camera_profile,
    K: np.ndarray,
) -> SurfaceCalibration:
    """較正ファイルがあれば読み込み、なければ手動4隅指定. スケール較正はmainループで行う."""
    if calib_path.exists():
        try:
            calibration = SurfaceCalibration.load(calib_path)
            print(f"Loaded calibration from {calib_path}")
            return calibration
        except Exception as e:
            print(f"Failed to load calibration: {e}")

    calibration = run_manual_calibration(cap, camera_profile, K)
    calibration.save(calib_path)
    print(f"Saved corner calibration to {calib_path}")
    return calibration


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

    異常スケール(例: 数十mの壁)が保存されると距離表示・判定が全て破綻するため、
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
            f"Re-specify corners with 'm' and retry."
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
    cap = camera_manager.start()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    base_calib_path = Path(config.get("calibration_path", "calibration.json"))
    calib_path = camera_manager.get_calibration_path(base_calib_path)

    profile = camera_manager.current_profile
    K = _get_camera_matrix(profile)

    model_path = ROOT / "models" / "hand_landmarker.task"
    tracker = HandTracker(model_path, num_hands=int(config["hand"].get("num_hands", 2)))

    calibration = load_or_init_calibration(cap, config, calib_path, profile, K)
    calibration = heal_loaded_calibration(calibration, config, calib_path)

    # 実測距離が指定されていれば直接スケール設定
    measured_cm = config["distances"].get("measured_surface_distance_cm", 0.0)
    if measured_cm > 0.0 and not calibration.is_ready:
        try:
            calibration = set_scale_from_measured_distance(calibration, measured_cm / 100.0)
            calibration.save(calib_path)
            print(f"Scale set from measured distance: {measured_cm}cm")
        except Exception as e:
            print(f"Failed to set scale from measured distance: {e}")

    hand_cfg = config["hand"]
    current_palm_width_m, pw_source = _get_palm_width_for_estimator(calibration, config)
    if pw_source == "calibrated":
        print(f"Using estimated palm width {current_palm_width_m*100:.1f}cm from calibration "
              f"(improves absolute-depth / virtual plane accuracy)")

    estimator = setup_estimator(calibration, config, palm_width_m=current_palm_width_m)
    role_tracker = HandRoleTracker(config["gesture"])
    interaction_detector = setup_interaction_detector(
        config, unit_mode=not calibration.is_ready,
        plane_size_m=_plane_size_m(calibration),
    )
    debug_enabled = bool(config.get("debug", False))

    cursor_smoother = EMASmoother(alpha=config["smoothing"]["cursor_alpha"])
    distance_smoother = ScalarEMA(alpha=config["smoothing"]["height_alpha"])

    win_cfg = config.get("windows", {})
    camera_win = win_cfg.get("camera", {"width": 1280, "height": 720})
    screen_win = win_cfg.get("screen", {"width": 640, "height": 360})
    side_win = win_cfg.get("side", {"width": 480, "height": 270})
    screen_view = ScreenView(width=screen_win["width"], height=screen_win["height"])

    # カメラウィンドウは WINDOW_NORMAL でユーザーリサイズ可能(初期サイズは config)
    cv2.namedWindow("Camera View", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Screen View")
    cv2.namedWindow("Side View")
    cv2.resizeWindow("Camera View", camera_win["width"], camera_win["height"])
    cv2.resizeWindow("Screen View", screen_win["width"], screen_win["height"])
    cv2.resizeWindow("Side View", side_win["width"], side_win["height"])

    # 仮想平面(空中平面)モード設定 (design.md §15)
    virtual_cfg = config.get("virtual_plane", {})
    virtual_default_cm = float(virtual_cfg.get("distance_cm", 60.0))
    virtual_min_cm = float(virtual_cfg.get("min_cm", 20.0))
    virtual_max_cm = float(virtual_cfg.get("max_cm", 200.0))
    virtual_step_cm = float(virtual_cfg.get("step_cm", 5.0))
    virtual_state_path = ROOT / virtual_cfg.get("state_path", "virtual_plane.json")
    virtual_distance_cm = min(
        max(load_saved_distance_cm(virtual_state_path, virtual_default_cm), virtual_min_cm),
        virtual_max_cm,
    )
    # Zキー仮想平面較正のタッチ参照(平面距離cm, 手幅px)。比率ベース推定の復元用。
    virtual_touch: tuple[float, float] | None = load_touch_reference(virtual_state_path)
    virtual_mode = False

    def _build_virtual_calibration() -> SurfaceCalibration:
        """現在の virtual_distance_cm で仮想平面を構築し、タッチ参照があれば適用する."""
        calib = build_virtual_plane_calibration(
            K, width, height, virtual_distance_cm / 100.0
        )
        if virtual_touch is not None:
            touch_cm, l_px = virtual_touch
            calib.touch_distance_m = touch_cm / 100.0
            calib.l_px_at_touch = float(l_px)
        return calib

    virtual_calibration = _build_virtual_calibration()
    if virtual_distance_cm != virtual_default_cm:
        print(f"Virtual plane distance restored from state: {virtual_distance_cm:.1f}cm")

    def _apply_plane_mode() -> None:
        """現在のモードに合わせて estimator / interaction を再設定し平滑化状態をリセット."""
        nonlocal interaction_detector
        active_calibration = virtual_calibration if virtual_mode else calibration
        estimator.set_calibration(active_calibration)
        if virtual_mode:
            interaction_detector = setup_interaction_detector(
                config, unit_mode=False, virtual_mode=True,
                plane_size_m=_plane_size_m(virtual_calibration),
            )
        else:
            interaction_detector = setup_interaction_detector(
                config, unit_mode=not calibration.is_ready,
                plane_size_m=_plane_size_m(calibration),
            )
        role_tracker.reset()
        cursor_smoother.reset()
        distance_smoother.reset()

    def _change_virtual_distance(delta_cm: float) -> None:
        """仮想平面距離をステップ調整し、状態ファイルに自動保存する."""
        nonlocal virtual_distance_cm, virtual_calibration
        new_cm = min(max(virtual_distance_cm + delta_cm, virtual_min_cm), virtual_max_cm)
        if new_cm == virtual_distance_cm:
            return
        virtual_distance_cm = new_cm
        try:
            virtual_calibration = _build_virtual_calibration()
        except Exception as e:
            print(f"Failed to rebuild virtual plane: {e}")
            return
        save_distance_cm(virtual_state_path, virtual_distance_cm)
        if virtual_mode:
            estimator.set_calibration(virtual_calibration)
            distance_smoother.reset()
        print(f"Virtual plane distance: {virtual_distance_cm:.1f}cm (saved)")

    def _reset_virtual_distance() -> None:
        """仮想平面距離を config のデフォルト値に戻す."""
        nonlocal virtual_distance_cm, virtual_calibration
        virtual_distance_cm = virtual_default_cm
        virtual_calibration = _build_virtual_calibration()
        save_distance_cm(virtual_state_path, virtual_distance_cm)
        if virtual_mode:
            estimator.set_calibration(virtual_calibration)
            distance_smoother.reset()
        print(f"Virtual plane distance reset to {virtual_distance_cm:.1f}cm")

    def _apply_virtual_plane_touch(estimation: dict) -> None:
        """Zキー仮想平面較正: 手の現在距離を仮想平面距離に設定する.

        手の深度(光軸方向距離)をそのまま平面距離とし、その瞬間の手幅ピクセルを
        タッチ参照(touch_distance_m / l_px_at_touch)として記録する。
        以後の距離推定は palm_width/focal に依存しない比率ベースになり、
        実在平面の指タッチ較正と同じ精度特性を得られる。
        設定値は state_path に保存され、仮想平面モードの記憶値として
        モード切替・再起動後に復元される。
        """
        nonlocal virtual_distance_cm, virtual_calibration, virtual_touch, interaction_detector
        new_cm = float(estimation["depth_m"]) * 100.0
        new_cm = min(max(new_cm, virtual_min_cm), virtual_max_cm)
        virtual_touch = (new_cm, float(estimation["l_px"]))
        virtual_distance_cm = new_cm
        virtual_calibration = _build_virtual_calibration()
        save_distance_cm(virtual_state_path, virtual_distance_cm, touch=virtual_touch)
        estimator.set_calibration(virtual_calibration)
        interaction_detector = setup_interaction_detector(
            config, unit_mode=False, virtual_mode=True,
            plane_size_m=_plane_size_m(virtual_calibration),
        )
        role_tracker.reset()
        cursor_smoother.reset()
        distance_smoother.reset()
        print(f"Virtual plane set to hand distance: {virtual_distance_cm:.1f}cm (saved)")

    fps = 0.0
    frame_count = 0
    fps_update_time = time.perf_counter()
    calibration_click_reported = False
    pending_scale_calibration = False
    pending_virtual_calibration = False
    pending_message_shown = False
    was_pointing = False

    profile = camera_manager.current_profile

    print(f"Start with camera {profile.camera_id} ({profile.name})")
    print("Keys: q=quit | c=next camera | m=manual corners | z=re-calibrate scale")
    print("      v=surface/virtual plane mode | Up/Down(+/-)=virtual distance | R=reset distance")
    print("      (virtual plane mode: z sets plane distance to hand distance)")
    print("Two-hand control: POINT with one hand, OPEN palm with the other (control hand)")
    print("       CLICK = make FIST with the control hand (release: OPEN palm)")
    print("       DRAG = keep FIST and move the pointing hand")
    if not calibration.is_ready:
        print("Scale not calibrated. Point near the surface and make FIST with the control hand to auto-calibrate.")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        now = time.perf_counter()
        frame_count += 1
        if now - fps_update_time >= 1.0:
            fps = frame_count / (now - fps_update_time)
            frame_count = 0
            fps_update_time = now

        hands, hands_world = tracker.detect(frame)
        roles = role_tracker.update(hands, hands_world)
        pointing_present = roles.pointing_landmarks is not None
        estimation = None
        cursor_norm = None
        distance_plane = None
        cursor_enabled = False

        dist_cfg = config["distances"]
        if virtual_mode:
            # 仮想平面距離は config の min/max にクランプ済みのため常に有効
            surface_valid = True
        else:
            surface_valid = (
                calibration.is_ready
                and dist_cfg["surface_min_cm"] / 100.0 <= calibration.plane_distance_cam <= dist_cfg["surface_max_cm"] / 100.0
            )

        # ポインティングハンドの再検出時は平滑化値をリセット(古い位置へのグライド防止)
        if pointing_present and not was_pointing:
            cursor_smoother.reset()
            distance_smoother.reset()
        was_pointing = pointing_present

        if pointing_present:
            # 深度推定・距離②③・手幅・カーソルはすべてポインティングハンド基準(§2)
            estimation = estimator.estimate(roles.pointing_landmarks, width, height)
            if estimation is not None:
                smoothed_cursor = cursor_smoother.update(estimation["cursor_norm"])
                cursor_norm = (float(smoothed_cursor[0]), float(smoothed_cursor[1]))
                smoothed_dist = distance_smoother.update(estimation["distance_plane_m"])
                distance_plane = smoothed_dist
                # カーソル表示ゲート(仮想平面モードは「平面の奥側の距離」基準)。判定自体は距離非依存。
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

        # 診断出力(debug): 秒1回、各手のmedian後直線性と状態をコンソールへ出力する。
        # 遠距離でパー/グー/指しポーズが成立しない事象の閾値調整用データ取得(§7.1)。
        if debug_enabled and frame_count == 0:
            def fmt_metrics(m: dict[str, float] | None) -> str:
                if not m:
                    return "idx=-- mid=-- rng=-- pnk=--"
                return (f"idx={m['index']:.2f} mid={m['middle']:.2f} "
                        f"rng={m['ring']:.2f} pnk={m['pinky']:.2f}")
            ctrl_name = roles.control_pose.name if roles.control_pose is not None else "NONE"
            print(f"POSEDBG state={state.name} ctrl_pose={ctrl_name} "
                  f"pointing[{fmt_metrics(roles.pointing_metrics)}] "
                  f"ctrl[{fmt_metrics(roles.control_metrics)}]")

        # zキー押下後の待ち較正(仮想平面モード): 手の現在距離を平面距離に設定
        if pending_virtual_calibration and virtual_mode:
            if estimation is not None:
                try:
                    _apply_virtual_plane_touch(estimation)
                except Exception as e:
                    print(f"Virtual plane calibration failed: {e}")
                pending_virtual_calibration = False
                pending_message_shown = False
            elif pointing_present and estimation is None:
                if not pending_message_shown:
                    print("Hand detected but 3D estimation failed. Adjust hand pose.")
                    pending_message_shown = True
            elif not pending_message_shown:
                print("Waiting for hand detection to set virtual plane distance...")
                pending_message_shown = True

        # zキー押下後の待受較正(実在平面モードのみ)
        if pending_scale_calibration and not virtual_mode:
            if estimation is not None:
                try:
                    calibration, estimated_pw = _apply_touch_calibration(calibration, estimation, config)
                    calibration.save(calib_path)
                    current_palm_width_m, pw_source = _get_palm_width_for_estimator(calibration, config)
                    if pw_source == "calibrated":
                        print(f"Estimated palm width: {current_palm_width_m*100:.1f}cm (saved to calibration)")
                    estimator = setup_estimator(calibration, config, palm_width_m=current_palm_width_m)
                    interaction_detector = setup_interaction_detector(
                        config, unit_mode=False,
                        plane_size_m=_plane_size_m(calibration),
                    )
                    role_tracker.reset()
                    cursor_smoother.reset()
                    distance_smoother.reset()
                    estimator.reset()
                    print(f"Scale calibrated: surface distance={calibration.plane_distance_cam*100:.1f}cm "
                          f"size={calibration.plane_width_m*100:.1f}x{calibration.plane_height_m*100:.1f}cm")
                    pending_scale_calibration = False
                    pending_message_shown = False
                    calibration_click_reported = False
                except Exception as e:
                    print(f"Scale calibration failed: {e}")
                    pending_scale_calibration = False
                    pending_message_shown = False
            elif pointing_present and estimation is None:
                if not pending_message_shown:
                    print("Hand detected but 3D estimation failed. Adjust hand pose.")
                    pending_message_shown = True
            elif not pending_message_shown:
                print("Waiting for hand detection to calibrate...")
                pending_message_shown = True

        # 実スケール未確定時はクリック判定成立+指先近接で自動較正(実在平面モードのみ、§5.2-A)。
        # クリック1回につき1回だけ、成立瞬間の平滑化距離でスナップショット判定する。
        elif not virtual_mode and not calibration.is_ready and state == InteractionState.CLICK:
            if not calibration_click_reported:
                calibration_click_reported = True
                proximity_unit = dist_cfg.get("calibration_touch_proximity_unit", 0.08)
                if distance_plane is not None and distance_plane <= proximity_unit:
                    try:
                        calibration, estimated_pw = _apply_touch_calibration(calibration, estimation, config)
                        calibration.save(calib_path)
                        current_palm_width_m, pw_source = _get_palm_width_for_estimator(calibration, config)
                        if pw_source == "calibrated":
                            print(f"Estimated palm width: {current_palm_width_m*100:.1f}cm (saved to calibration)")
                        estimator = setup_estimator(calibration, config, palm_width_m=current_palm_width_m)
                        interaction_detector = setup_interaction_detector(
                            config, unit_mode=False,
                            plane_size_m=_plane_size_m(calibration),
                        )
                        role_tracker.reset()
                        cursor_smoother.reset()
                        distance_smoother.reset()
                        estimator.reset()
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

        hint_text = ""
        if not virtual_mode and not calibration.is_ready:
            if not pointing_present:
                hint_text = "Show both hands: POINT with one hand"
            elif roles.control_pose != HandPose.OPEN:
                hint_text = "OPEN palm with the other hand (control hand)"
            elif estimation is None:
                hint_text = "Adjust pointing hand pose (depth estimation failed)"
            elif state != InteractionState.CLICK:
                hint_text = "Near surface, make FIST with the control hand to calibrate"

        active_calibration = virtual_calibration if virtual_mode else calibration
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
            frame, active_calibration, detected_hands, estimation, state,
            roles.control_pose, fps,
            profile_name=profile.name, hint_text=hint_text,
            smoothed_distance_plane_m=distance_plane,
            mode_label="VIRTUAL PLANE" if virtual_mode else "SURFACE",
            virtual_distance_cm=virtual_distance_cm if virtual_mode else None,
            debug_metrics={
                "pointing": roles.pointing_metrics,
                "control": roles.control_metrics,
            } if debug_enabled else None,
        )
        # カーソル表示: 非操作中(IDLE/ARMED)は距離ゲート準拠、操作中(CLICK/DRAG)は
        # ポーズベースのため距離に係わらず常時表示。カーソルは押し込み固定せず
        # ポインティングハンドに常時追従する(§8)。
        if state in (InteractionState.CLICK, InteractionState.DRAG):
            render_cursor = cursor_norm
        else:
            render_cursor = cursor_norm if cursor_enabled else None
        screen_canvas = screen_view.render(
            render_cursor, state, distance_plane, fps,
            mode_label="VIRTUAL PLANE" if virtual_mode else "",
            control_label=ctrl_label,
        )
        side_canvas = draw_side_view(side_win["width"], side_win["height"], estimation, state)

        cv2.imshow("Camera View", camera_view)
        cv2.imshow("Screen View", screen_canvas)
        cv2.imshow("Side View", side_canvas)

        key_raw = cv2.waitKey(1)
        key = key_raw & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("v"), ord("V")):
            virtual_mode = not virtual_mode
            pending_scale_calibration = False
            pending_message_shown = False
            _apply_plane_mode()
            if virtual_mode:
                print(f"Virtual plane mode: distance={virtual_distance_cm:.1f}cm "
                      f"size={virtual_calibration.plane_width_m*100:.1f}x"
                      f"{virtual_calibration.plane_height_m*100:.1f}cm")
                print("Position: camera -> plane -> hand. Move your hand closer to the camera to approach the plane.")
                print("Press 'z' to set the plane distance to your hand's current distance.")
                if calibration.palm_width_m_est <= 0.0:
                    print("Tip: run surface scale calibration once (point + FIST at the wall) to "
                          "auto-tune palm width for more accurate virtual-plane depth.")
            else:
                print("Surface (real plane) mode")
        elif _is_arrow_key(key_raw, "up") or key in (ord("+"), ord("=")):
            _change_virtual_distance(+virtual_step_cm)
        elif _is_arrow_key(key_raw, "down") or key == ord("-"):
            _change_virtual_distance(-virtual_step_cm)
        elif key in (ord("r"), ord("R")):
            _reset_virtual_distance()
        elif key == ord("c"):
            camera_manager.next_camera()
            cap = camera_manager.start()
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            calib_path = camera_manager.get_calibration_path(base_calib_path)
            profile = camera_manager.current_profile
            K = _get_camera_matrix(profile)
            print(f"Switched to camera {profile.camera_id} ({profile.name})")
            calibration = load_or_init_calibration(cap, config, calib_path, profile, K)
            calibration = heal_loaded_calibration(calibration, config, calib_path)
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
            calibration_click_reported = False
            # 仮想平面は新しいカメラの K・解像度で再構築。
            # 手幅ピクセルのタッチ参照はカメラ依存のため無効化する。
            virtual_touch = None
            clear_touch_reference(virtual_state_path)
            virtual_calibration = _build_virtual_calibration()
            _apply_plane_mode()
        elif key == ord("m"):
            if virtual_mode:
                print("Manual corners are surface-mode only. Press 'v' to switch back.")
            else:
                calibration = run_manual_calibration(cap, profile, K)
                calibration.save(calib_path)
                estimator = setup_estimator(calibration, config, palm_width_m=current_palm_width_m)
                interaction_detector = setup_interaction_detector(config, unit_mode=True)
                role_tracker.reset()
                cursor_smoother.reset()
                distance_smoother.reset()
                estimator.reset()
                screen_view.reset()
                calibration_click_reported = False
                print("Corner calibration updated. Point near the surface and make FIST with the control hand to calibrate scale.")
        elif key == ord("z"):
            if virtual_mode:
                # 仮想平面モード: 次のポインティングハンド検出フレームで手の距離を平面距離に設定
                pending_virtual_calibration = True
                pending_message_shown = False
                print("z pressed: virtual plane distance will be set to the hand distance on next hand detection.")
            elif calibration.corners_image is None:
                print("Cannot calibrate: surface corners not set. Press 'm' first.")
            else:
                pending_scale_calibration = True
                pending_message_shown = False
                print("z pressed: will calibrate scale on next hand detection.")

    tracker.close()
    camera_manager.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
