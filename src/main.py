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
    run_full_calibration,
    run_finger_touch_calibration,
)
from src.camera_manager import CameraManager, load_camera_profiles
from src.common import load_config
from src.interaction.interaction_detector import InteractionDetector, InteractionState
from src.interaction.smoother import EMASmoother, ScalarEMA
from src.tracking.finger_3d import Finger3DEstimator
from src.tracking.hand_tracker import HandTracker
from src.tracking.pose_gesture import PoseGestureDetector
from src.ui.overlay import draw_side_view, draw_tracking_overlay
from src.ui.screen_view import ScreenView


def setup_estimator(calibration: SurfaceCalibration, config: dict) -> Finger3DEstimator:
    return Finger3DEstimator(
        calibration,
        palm_width_m=config["hand"]["palm_width_m"],
        use_average_focal=True,
    )


def setup_gesture_detector(config: dict) -> PoseGestureDetector:
    gesture_cfg = config["gesture"]
    return PoseGestureDetector(
        straightness_threshold=gesture_cfg["straightness_threshold"],
        curl_threshold=gesture_cfg["curl_threshold"],
        debounce_frames=gesture_cfg["debounce_frames"],
    )


def setup_interaction_detector(config: dict, unit_mode: bool = False) -> InteractionDetector:
    dist_cfg = config["distances"]
    if unit_mode:
        return InteractionDetector(
            cursor_enable_m=dist_cfg["calibration_cursor_enable_unit"],
            click_on_m=dist_cfg["calibration_click_on_unit"],
            click_off_m=dist_cfg["calibration_click_on_unit"] * 1.5,
            debounce_frames=config["gesture"]["debounce_frames"],
            drag_threshold_norm=config["interaction"]["drag_threshold_norm"],
        )
    return InteractionDetector(
        cursor_enable_m=dist_cfg["cursor_enable_cm"] / 100.0,
        click_on_m=dist_cfg["click_on_cm"] / 100.0,
        click_off_m=dist_cfg["click_off_cm"] / 100.0,
        debounce_frames=config["gesture"]["debounce_frames"],
        drag_threshold_norm=config["interaction"]["drag_threshold_norm"],
    )


def run_manual_calibration(
    cap: cv2.VideoCapture,
    camera_profile,
) -> SurfaceCalibration:
    """手動4隅指定で平面領域を設定."""
    print("Manual surface calibration: click 4 corners (TL, TR, BR, BL)")
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Failed to capture frame for calibration")
    return run_full_calibration(frame, camera_profile)


def load_or_init_calibration(
    cap: cv2.VideoCapture,
    config: dict,
    calib_path: Path,
    camera_profile,
) -> SurfaceCalibration:
    """較正ファイルがあれば読み込み、なければ手動4隅指定. スケール較正はmainループで行う."""
    if calib_path.exists():
        try:
            calibration = SurfaceCalibration.load(calib_path)
            print(f"Loaded calibration from {calib_path}")
            return calibration
        except Exception as e:
            print(f"Failed to load calibration: {e}")

    calibration = run_manual_calibration(cap, camera_profile)
    calibration.save(calib_path)
    print(f"Saved corner calibration to {calib_path}")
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

    model_path = ROOT / "models" / "hand_landmarker.task"
    tracker = HandTracker(model_path)

    calibration = load_or_init_calibration(cap, config, calib_path, camera_manager.current_profile)
    estimator = setup_estimator(calibration, config)
    gesture_detector = setup_gesture_detector(config)
    interaction_detector = setup_interaction_detector(config, unit_mode=not calibration.is_ready)

    cursor_smoother = EMASmoother(alpha=config["smoothing"]["cursor_alpha"])
    distance_smoother = ScalarEMA(alpha=config["smoothing"]["height_alpha"])

    win_cfg = config.get("windows", {})
    camera_win = win_cfg.get("camera", {"width": 1280, "height": 720})
    screen_win = win_cfg.get("screen", {"width": 640, "height": 360})
    side_win = win_cfg.get("side", {"width": 480, "height": 270})
    screen_view = ScreenView(width=screen_win["width"], height=screen_win["height"])

    cv2.namedWindow("Camera View")
    cv2.namedWindow("Screen View")
    cv2.namedWindow("Side View")
    cv2.resizeWindow("Camera View", camera_win["width"], camera_win["height"])
    cv2.resizeWindow("Screen View", screen_win["width"], screen_win["height"])
    cv2.resizeWindow("Side View", side_win["width"], side_win["height"])

    fps = 0.0
    frame_count = 0
    fps_update_time = time.perf_counter()
    calibration_click_reported = False
    pending_scale_calibration = False
    pending_message_shown = False

    profile = camera_manager.current_profile
    print(f"Start with camera {profile.camera_id} ({profile.name})")
    print("Keys: q=quit | c=next camera | m=manual corners | z=re-calibrate scale")
    if not calibration.is_ready:
        print("Scale not calibrated. Point at the surface (POINTING pose) and move close to auto-calibrate.")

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

        hands = tracker.detect(frame)
        landmarks = hands[0] if hands else None
        estimation = None
        cursor_norm = None
        distance_plane = None
        pointing = False
        cursor_enabled = False

        dist_cfg = config["distances"]
        surface_valid = (
            calibration.is_ready
            and dist_cfg["surface_min_cm"] / 100.0 <= calibration.plane_distance_cam <= dist_cfg["surface_max_cm"] / 100.0
        )

        if landmarks is not None:
            estimation = estimator.estimate(landmarks, width, height)
            if estimation is not None:
                pointing = gesture_detector.detect(landmarks, width, height)
                smoothed_cursor = cursor_smoother.update(estimation["cursor_norm"])
                cursor_norm = (float(smoothed_cursor[0]), float(smoothed_cursor[1]))
                smoothed_dist = distance_smoother.update(estimation["distance_plane_m"])
                distance_plane = smoothed_dist
                cursor_enabled = distance_plane <= interaction_detector.cursor_enable_m

        state = interaction_detector.update(cursor_enabled, pointing, distance_plane, cursor_norm)

        # zキー押下後の待受較正
        if pending_scale_calibration:
            if estimation is not None:
                try:
                    calibration = try_scale_calibration(calibration, estimation)
                    calibration.save(calib_path)
                    estimator = setup_estimator(calibration, config)
                    interaction_detector = setup_interaction_detector(config, unit_mode=False)
                    cursor_smoother.reset()
                    distance_smoother.reset()
                    print(f"Scale calibrated: surface distance={calibration.plane_distance_cam*100:.1f}cm "
                          f"size={calibration.plane_width_m*100:.1f}x{calibration.plane_height_m*100:.1f}cm")
                    pending_scale_calibration = False
                    pending_message_shown = False
                    calibration_click_reported = False
                except Exception as e:
                    print(f"Scale calibration failed: {e}")
                    pending_scale_calibration = False
                    pending_message_shown = False
            elif landmarks is not None and estimation is None:
                if not pending_message_shown:
                    print("Hand detected but 3D estimation failed. Adjust hand pose.")
                    pending_message_shown = True
            elif not pending_message_shown:
                print("Waiting for hand detection to calibrate...")
                pending_message_shown = True

        # 実スケール未確定時はクリック判定で自動較正
        elif not calibration.is_ready and state in (InteractionState.CLICK, InteractionState.DRAG):
            try:
                calibration = try_scale_calibration(calibration, estimation)
                calibration.save(calib_path)
                estimator = setup_estimator(calibration, config)
                interaction_detector = setup_interaction_detector(config, unit_mode=False)
                cursor_smoother.reset()
                distance_smoother.reset()
                print(f"Auto scale calibrated: surface distance={calibration.plane_distance_cam*100:.1f}cm "
                      f"size={calibration.plane_width_m*100:.1f}x{calibration.plane_height_m*100:.1f}cm")
                calibration_click_reported = False
            except Exception as e:
                if not calibration_click_reported:
                    print(f"Scale calibration failed: {e}")
                    calibration_click_reported = True

        hint_text = ""
        if not calibration.is_ready:
            if estimation is None:
                hint_text = "Show hand to calibrate"
            elif not pointing:
                hint_text = "POINTING pose: extend index, curl others"
            elif state not in (InteractionState.CLICK, InteractionState.DRAG):
                hint_text = "Move finger closer to surface"

        camera_view = draw_tracking_overlay(
            frame, calibration, landmarks, estimation, state, pointing, fps,
            profile_name=profile.name, hint_text=hint_text,
        )
        screen_canvas = screen_view.render(cursor_norm, state, distance_plane, fps)
        side_canvas = draw_side_view(side_win["width"], side_win["height"], estimation, state)

        cv2.imshow("Camera View", camera_view)
        cv2.imshow("Screen View", screen_canvas)
        cv2.imshow("Side View", side_canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            camera_manager.next_camera()
            cap = camera_manager.start()
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            calib_path = camera_manager.get_calibration_path(base_calib_path)
            profile = camera_manager.current_profile
            print(f"Switched to camera {profile.camera_id} ({profile.name})")
            calibration = load_or_init_calibration(cap, config, calib_path, profile)
            estimator = setup_estimator(calibration, config)
            interaction_detector = setup_interaction_detector(config, unit_mode=not calibration.is_ready)
            gesture_detector.reset()
            cursor_smoother.reset()
            distance_smoother.reset()
            screen_view.reset()
            calibration_click_reported = False
        elif key == ord("m"):
            calibration = run_manual_calibration(cap, profile)
            calibration.save(calib_path)
            estimator = setup_estimator(calibration, config)
            interaction_detector = setup_interaction_detector(config, unit_mode=True)
            gesture_detector.reset()
            cursor_smoother.reset()
            distance_smoother.reset()
            screen_view.reset()
            calibration_click_reported = False
            print("Corner calibration updated. Point at surface to calibrate scale.")
        elif key == ord("z"):
            if calibration.corners_image is None:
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
