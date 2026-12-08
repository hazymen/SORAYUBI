"""グリッド点誘導精度テスト→CSV出力."""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.surface_calib import SurfaceCalibration
from src.camera_manager import CameraManager, load_camera_profiles
from src.common import load_config
from src.interaction.interaction_detector import InteractionDetector, InteractionState
from src.interaction.smoother import EMASmoother, ScalarEMA
from src.tracking.finger_3d import Finger3DEstimator
from src.tracking.hand_tracker import HandTracker
from src.tracking.pose_gesture import HandPose, PoseGestureDetector
from src.tracking.press_gesture import PressDetector
from src.ui.screen_view import ScreenView


def generate_grid(rows: int, cols: int) -> list[tuple[float, float]]:
    points = []
    for r in range(rows):
        for c in range(cols):
            ny = (r + 1) / (rows + 1)
            nx = (c + 1) / (cols + 1)
            points.append((nx, ny))
    return points


def run_accuracy_test():
    config = load_config()
    profiles = load_camera_profiles(config)
    camera_index = config.get("camera_index", 0)
    camera_manager = CameraManager(profiles, camera_index)
    cap = camera_manager.start()

    base_calib_path = Path(config.get("calibration_path", "calibration.json"))
    calib_path = camera_manager.get_calibration_path(base_calib_path)
    if not calib_path.exists():
        raise FileNotFoundError(f"Calibration not found: {calib_path}. Run main.py first.")
    calibration = SurfaceCalibration.load(calib_path)
    if not calibration.is_ready:
        raise RuntimeError(f"Calibration scale not set: {calib_path}")

    model_path = ROOT / "models" / "hand_landmarker.task"
    tracker = HandTracker(model_path)
    hand_cfg = config["hand"]
    palm_width_m = hand_cfg.get("palm_width_cm", hand_cfg["palm_width_m"] * 100.0) / 100.0
    smoothing_cfg = config.get("smoothing", {})
    estimator = Finger3DEstimator(
        calibration,
        palm_width_m=palm_width_m,
        use_average_focal=True,
        width_alpha=smoothing_cfg.get("width_alpha", 0.3),
        width_filter=smoothing_cfg.get("width_filter", "median"),
        width_window=smoothing_cfg.get("width_window", 7),
        width_outlier_ratio=smoothing_cfg.get("width_outlier_ratio", 0.20),
    )
    gesture_detector = PoseGestureDetector(
        straightness_threshold=config["gesture"]["straightness_threshold"],
        curl_threshold=config["gesture"]["curl_threshold"],
        thumb_open_ratio=config["gesture"].get("thumb_open_ratio", 0.70),
        debounce_frames=config["gesture"]["debounce_frames"],
    )
    press_detector = PressDetector(
        press_on_deg=config["gesture"].get("press_on_deg", 12.0),
        press_off_deg=config["gesture"].get("press_off_deg", 6.0),
        press_debounce_frames=config["gesture"].get("press_debounce_frames", 3),
        release_debounce_frames=config["gesture"].get("press_release_debounce_frames", 5),
        pitch_alpha=config["gesture"].get("pitch_alpha", 0.3),
        reference_adapt_rate=config["gesture"].get("press_reference_adapt_rate", 0.05),
    )
    # 判定はポーズ+押し込み(距離非依存)。距離はカーソル表示ゲートのみ。
    interaction_detector = InteractionDetector(
        cursor_enable_m=config["distances"]["cursor_enable_cm"] / 100.0,
    )
    cursor_smoother = EMASmoother(alpha=config["smoothing"]["cursor_alpha"])
    distance_smoother = ScalarEMA(alpha=config["smoothing"]["height_alpha"])

    win_cfg = config.get("windows", {})
    screen_win = win_cfg.get("screen", {"width": 640, "height": 360})
    screen_view = ScreenView(width=screen_win["width"], height=screen_win["height"])

    grid = generate_grid(config["eval"]["grid_rows"], config["eval"]["grid_cols"])
    hold_seconds = config["eval"]["hold_seconds"]
    records = []

    print(f"Accuracy test: {len(grid)} points, hold for {hold_seconds}s each.")
    print("Press SPACE to start each point, q to abort.")

    cv2.namedWindow("Accuracy Test")
    cv2.resizeWindow("Accuracy Test", screen_win["width"], screen_win["height"])

    for idx, target in enumerate(grid):
        waiting = True
        while waiting:
            ok, frame = cap.read()
            if not ok:
                continue
            canvas = screen_view.render(target, InteractionState.IDLE, None, 0.0)
            cv2.putText(canvas, f"Point {idx+1}/{len(grid)}  Press SPACE",
                        (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("Accuracy Test", canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                camera_manager.release()
                tracker.close()
                cv2.destroyAllWindows()
                return
            if key == ord(" "):
                waiting = False

        samples = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < hold_seconds:
            ok, frame = cap.read()
            if not ok:
                continue
            hands, hands_world = tracker.detect(frame)
            if hands:
                landmarks = hands[0]
                world_landmarks = hands_world[0] if hands_world else None
                est = estimator.estimate(landmarks, int(cap.get(3)), int(cap.get(4)))
                if est is not None:
                    pose = gesture_detector.detect(landmarks, int(cap.get(3)), int(cap.get(4)))
                    pressed = False
                    if pose == HandPose.CLICK_POSE:
                        pressed = press_detector.update(world_landmarks)
                    else:
                        press_detector.reset()
                    smoothed_cursor = cursor_smoother.update(est["cursor_norm"])
                    smoothed_dist = distance_smoother.update(est["distance_plane_m"])
                    state = interaction_detector.update(
                        pose,
                        pressed,
                        (float(smoothed_cursor[0]), float(smoothed_cursor[1])),
                    )
                    samples.append({
                        "target_nx": target[0],
                        "target_ny": target[1],
                        "measured_nx": float(smoothed_cursor[0]),
                        "measured_ny": float(smoothed_cursor[1]),
                        "distance_plane_m": smoothed_dist,
                        "state": state.name,
                    })
            canvas = screen_view.render(target, InteractionState.IDLE, None, 0.0)
            cv2.putText(canvas, f"Sampling {idx+1}/{len(grid)}...",
                        (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Accuracy Test", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if samples:
            avg = {
                "target_nx": target[0],
                "target_ny": target[1],
                "measured_nx": float(np.mean([s["measured_nx"] for s in samples])),
                "measured_ny": float(np.mean([s["measured_ny"] for s in samples])),
                "distance_plane_m": float(np.mean([s["distance_plane_m"] for s in samples])),
                "n_samples": len(samples),
                "error_norm": float(np.hypot(
                    np.mean([s["measured_nx"] for s in samples]) - target[0],
                    np.mean([s["measured_ny"] for s in samples]) - target[1],
                )),
            }
            records.append(avg)
            print(f"Point {idx+1}: error={avg['error_norm']:.4f} n={avg['n_samples']}")

    camera_manager.release()
    tracker.close()
    cv2.destroyAllWindows()

    out_dir = Path(config["eval"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"accuracy_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "target_nx", "target_ny", "measured_nx", "measured_ny",
            "distance_plane_m", "n_samples", "error_norm",
        ])
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved: {out_file}")

    if records:
        errors = [r["error_norm"] for r in records]
        print(f"Mean normalized error: {np.mean(errors):.4f}")
        print(f"Std  normalized error: {np.std(errors):.4f}")


if __name__ == "__main__":
    run_accuracy_test()
