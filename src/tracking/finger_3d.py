"""指先の3次元位置推定と3距離算出."""
from __future__ import annotations

import numpy as np

from src.calibration.surface_calib import SurfaceCalibration
from src.tracking.hand_tracker import HandTracker


class Finger3DEstimator:
    """単一カメラ+幾何で指先3D位置・3距離を推定."""

    INDEX_TIP_ID = HandTracker.INDEX_TIP_ID
    INDEX_MCP_ID = 5   # 人差し指MCP
    PINKY_MCP_ID = 17  # 小指MCP（深度手がかり: 手の幅）

    def __init__(
        self,
        calibration: SurfaceCalibration,
        palm_width_m: float = 0.085,
        use_average_focal: bool = True,
    ):
        self.calib = calibration
        self.palm_width_m = palm_width_m
        self.fx = calibration.K[0, 0]
        self.fy = calibration.K[1, 1]
        self.focal = (self.fx + self.fy) / 2.0 if use_average_focal else self.fx

    def _estimate_depth(self, landmarks: dict[int, tuple], image_width: int, image_height: int) -> float:
        if self.INDEX_MCP_ID not in landmarks or self.PINKY_MCP_ID not in landmarks:
            raise ValueError("Missing hand-width landmarks")
        mcp_norm = landmarks[self.INDEX_MCP_ID]
        pinky_norm = landmarks[self.PINKY_MCP_ID]
        u1 = mcp_norm[0] * image_width
        v1 = mcp_norm[1] * image_height
        u2 = pinky_norm[0] * image_width
        v2 = pinky_norm[1] * image_height
        l_px = np.hypot(u1 - u2, v1 - v2)
        if l_px < 1.0:
            raise ValueError("Hand width too small in image")
        return self.focal * self.palm_width_m / l_px

    def estimate(
        self,
        landmarks: dict[int, tuple],
        image_width: int,
        image_height: int,
    ) -> dict | None:
        """指先の3D位置と3距離を推定.

        Returns:
            {
                "tip_image": (u, v),          # 画像座標(ピクセル)
                "cursor_plane_m": (x, y),     # 平面上のカーソル位置(メートル)
                "cursor_norm": (nx, ny),      # 正規化平面座標 [0,1]
                "X_cam": (X, Y, Z),           # カメラ座標系(m)
                "distance_camera_m": float,   # 指〜カメラ距離
                "distance_plane_m": float,    # 指〜平面距離(h)
                "depth_m": float,             # 推定深度(Z)
            }
        """
        if self.INDEX_TIP_ID not in landmarks:
            return None

        try:
            z = self._estimate_depth(landmarks, image_width, image_height)
        except ValueError:
            return None

        tip_norm = landmarks[self.INDEX_TIP_ID]
        u_tip = tip_norm[0] * image_width
        v_tip = tip_norm[1] * image_height

        Kinv = np.linalg.inv(self.calib.K)
        uv1 = np.array([u_tip, v_tip, 1.0], dtype=np.float32)
        v = Kinv @ uv1
        X_cam = z * v

        distance_camera_m = float(np.linalg.norm(X_cam))

        # 指先3D位置を平面へ垂直投影した位置をカーソルとする
        X_plane_xy, distance_plane = self.calib.camera_to_plane(X_cam)
        cursor_plane_m = (float(X_plane_xy[0]), float(X_plane_xy[1]))
        if self.calib.is_ready:
            nx = float(X_plane_xy[0] / self.calib.plane_width_m) if self.calib.plane_width_m > 0 else 0.0
            ny = float(X_plane_xy[1] / self.calib.plane_height_m) if self.calib.plane_height_m > 0 else 0.0
            distance_plane_m = distance_plane
        else:
            # scale未確定時は単位スケールのまま利用
            nx = cursor_plane_m[0]
            ny = cursor_plane_m[1]
            distance_plane_m = distance_plane

        return {
            "tip_image": (float(u_tip), float(v_tip)),
            "cursor_plane_m": cursor_plane_m,
            "cursor_norm": (nx, ny),
            "X_cam": (float(X_cam[0]), float(X_cam[1]), float(X_cam[2])),
            "distance_camera_m": distance_camera_m,
            "distance_plane_m": distance_plane_m,
            "depth_m": float(z),
        }
