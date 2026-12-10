"""カメラ映像への重畳表示."""
from __future__ import annotations

import cv2
import numpy as np

from src.calibration.surface_calib import SurfaceCalibration
from src.interaction.interaction_detector import InteractionState
from src.tracking.hand_tracker import HandTracker
from src.tracking.pose_gesture import HandPose

# MediaPipe 手の骨格接続
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

ROLE_COLORS = {
    "POINT": (0, 255, 0),
    "CONTROL": (255, 255, 0),
}


def draw_hand_skeleton(
    frame: np.ndarray,
    landmarks: dict[int, tuple],
    color: tuple = (0, 255, 0),
    role_label: str = "",
) -> np.ndarray:
    """手ランドマークと骨格を描画. role_label があれば手首付近に役割を表示."""
    h, w = frame.shape[:2]
    pts = {}
    for idx, lm in landmarks.items():
        px = int(lm[0] * w)
        py = int(lm[1] * h)
        pts[idx] = (px, py)
        cv2.circle(frame, (px, py), 3, color, -1)
    for a, b in HAND_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], color, 1)
    if HandTracker.INDEX_TIP_ID in pts:
        cv2.circle(frame, pts[HandTracker.INDEX_TIP_ID], 6, (0, 0, 255), 2)
    if role_label and 0 in pts:
        cv2.putText(frame, role_label, (pts[0][0] + 8, pts[0][1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return frame


def draw_surface_overlay(
    frame: np.ndarray,
    calibration: SurfaceCalibration | None,
    virtual: bool = False,
) -> np.ndarray:
    """平面4隅枠を重畳. virtual=True の場合は仮想平面(画像全域)を表示."""
    out = frame.copy()
    if virtual:
        color = (255, 255, 0)
        h, w = out.shape[:2]
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), color, 2)
        return out
    if calibration is None or calibration.corners_image is None:
        cv2.putText(out, "NOT CALIBRATED", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return out
    pts = calibration.corners_image.astype(np.int32).reshape((-1, 1, 2))
    color = (0, 255, 255) if calibration.is_ready else (0, 165, 255)
    cv2.polylines(out, [pts], True, color, 2)
    for i, (x, y) in enumerate(pts.reshape(-1, 2)):
        cv2.circle(out, (x, y), 4, color, -1)
        cv2.putText(out, str(i), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if not calibration.is_ready:
        cv2.putText(out, "SCALE NOT CALIBRATED - POINT near surface, then OPEN+FIST control hand",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
        cv2.putText(out, "or press 'z' while pointing at the surface",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
    return out


def draw_tracking_overlay(
    frame: np.ndarray,
    calibration: SurfaceCalibration | None,
    detected_hands: list[tuple[dict[int, tuple], str]],
    estimation: dict | None,
    state: InteractionState,
    control_pose: HandPose | None,
    fps: float,
    profile_name: str = "",
    hint_text: str = "",
    smoothed_distance_plane_m: float | None = None,
    mode_label: str = "",
    virtual_distance_cm: float | None = None,
    debug_metrics: dict | None = None,
) -> np.ndarray:
    """追跡情報を重畳.

    Args:
        detected_hands: (landmarks, 役割ラベル) のリスト。ラベルは
            "POINT" / "CONTROL" / "" (未割り当て)。
        control_pose: コントロールハンドの確定ポーズ(§7.1)。不在時は None。
        debug_metrics: debug=true 時の判定生値 {"pointing": {...}|None, "control": {...}|None}。
        virtual_distance_cm: 仮想平面モード時の平面距離(cm). None なら実在平面モード扱い.
    """
    out = frame.copy()
    out = draw_surface_overlay(out, calibration, virtual=virtual_distance_cm is not None)
    for landmarks, role_label in detected_hands:
        color = ROLE_COLORS.get(role_label, (0, 255, 0))
        out = draw_hand_skeleton(out, landmarks, color, role_label)

    y_offset = 30
    cv2.putText(out, f"Cam: {profile_name}", (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    y_offset += 25
    if mode_label:
        color = (255, 255, 0) if virtual_distance_cm is not None else (0, 255, 0)
        cv2.putText(out, f"Mode: {mode_label}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y_offset += 25
    if virtual_distance_cm is not None:
        cv2.putText(out, f"Virtual dist: {virtual_distance_cm:.1f}cm  [Up/Down: adjust, R: reset]",
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
        y_offset += 22
    if hint_text:
        cv2.putText(out, hint_text, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_offset += 25

    if virtual_distance_cm is None and calibration is not None and calibration.is_ready:
        cv2.putText(out, f"Surface dist: {calibration.plane_distance_cam*100:.1f}cm",
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        y_offset += 22

    # 距離②③・手幅はポインティングハンド基準(§2)
    if estimation is not None:
        u, v = estimation["tip_image"]
        d_cam = estimation.get("distance_camera_m", 0.0)
        d_plane = estimation.get("distance_plane_m", 0.0)
        state_text = state.name
        pose_text = {
            HandPose.POINTING: "POINTING",
            HandPose.OPEN: "OPEN",
            HandPose.FIST: "FIST",
        }.get(control_pose, "NONE") if control_pose is not None else "NONE"
        color = (0, 0, 255) if state in (InteractionState.CLICK, InteractionState.DRAG) else (0, 255, 255)
        cv2.circle(out, (int(u), int(v)), 8, color, 2)
        cv2.putText(out, f"{state_text} | ctrl={pose_text}", (int(u) + 10, int(v) - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        dist_text = f"d_cam={d_cam*100:.1f}cm d_plane(raw)={d_plane*100:.1f}cm"
        if smoothed_distance_plane_m is not None:
            dist_text += f" smooth={smoothed_distance_plane_m*100:.1f}cm"
        cv2.putText(out, dist_text, (int(u) + 10, int(v) - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        l_px = estimation.get("l_px")
        if l_px is not None:
            text = f"hand_width_px={l_px:.1f}px"
            l_f = estimation.get("l_px_filtered")
            if l_f is not None:
                text += f" (filt={l_f:.1f})"
            cv2.putText(out, text,
                        (int(u) + 10, int(v) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.putText(out, f"FPS: {fps:.1f}", (10, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if debug_metrics:
        y = out.shape[0] - 35
        for label, key in (("P", "pointing"), ("C", "control")):
            m = debug_metrics.get(key)
            if m:
                dbg = (f"DBG{label} idx={m.get('index', 0.0):.2f} mid={m.get('middle', 0.0):.2f} "
                       f"rng={m.get('ring', 0.0):.2f} pnk={m.get('pinky', 0.0):.2f}")
                cv2.putText(out, dbg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
                y -= 20
    return out


def draw_side_view(
    width: int,
    height: int,
    estimation: dict | None,
    state: InteractionState,
    max_h_m: float = 0.15,
) -> np.ndarray:
    """側面図で指の高さを表示."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.line(canvas, (50, 20), (50, height - 20), (200, 200, 200), 2)
    cv2.line(canvas, (50, height - 20), (width - 20, height - 20), (200, 200, 200), 2)
    cv2.putText(canvas, "surface", (10, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(canvas, "h", (width // 2, height - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    if estimation is not None:
        h = max(0.0, min(estimation.get("distance_plane_m", 0.0), max_h_m))
        x = int(50 + (width - 70) * (h / max_h_m))
        y = height // 2
        color = (0, 0, 255) if state in (InteractionState.CLICK, InteractionState.DRAG) else (0, 255, 255)
        cv2.circle(canvas, (x, y), 8, color, -1)
        cv2.putText(canvas, f"{h*100:.1f}cm", (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return canvas
