"""平面領域の手動指定と指タッチ較正による実スケール化."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.calibration.manual_calib import ManualCalibrator
from src.common import order_points


@dataclass
class SurfaceCalibration:
    """平面較正データ.

    solvePnP で得た単位スケールの姿勢(rvec, tvec)に、指タッチ較正で得た
    実スケール係数 scale を掛け合わせてメートル単位の平面を表現する.
    scale=0 の間は単位スケールで動作し、平面法線・単位距離は利用可能.
    """

    K: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    scale: float
    corners_image: np.ndarray
    # 派生値
    plane_normal_cam: np.ndarray = field(default_factory=lambda: np.zeros(3))
    plane_distance_unit: float = 0.0
    plane_distance_cam: float = 0.0
    plane_width_m: float = 0.0
    plane_height_m: float = 0.0
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t_real: np.ndarray = field(default_factory=lambda: np.zeros(3))
    H_image_to_plane: np.ndarray = field(default_factory=lambda: np.eye(3))
    H_image_to_plane_unit: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self):
        self.rvec = np.array(self.rvec, dtype=np.float32).reshape(3)
        self.tvec = np.array(self.tvec, dtype=np.float32).reshape(3)
        self.corners_image = np.array(self.corners_image, dtype=np.float32).reshape(4, 2)
        self.R = cv2.Rodrigues(self.rvec)[0].astype(np.float32)
        self._update_derived()

    def _update_derived(self):
        # 平面法線（カメラ座標系）= Rの3列目（plane z-axis）
        n = self.R[:, 2].astype(np.float32)
        self.plane_normal_cam = n / (np.linalg.norm(n) + 1e-9)
        self.plane_distance_unit = float(np.dot(self.plane_normal_cam, self.tvec))

        # 単位スケールホモグラフィー（常に利用可能）
        unit_corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        self.H_image_to_plane_unit, _ = cv2.findHomography(
            self.corners_image, unit_corners, method=0
        )

        if self.scale <= 0:
            self.plane_distance_cam = 0.0
            self.plane_width_m = 0.0
            self.plane_height_m = 0.0
            self.t_real = np.zeros(3, dtype=np.float32)
            self.H_image_to_plane = np.eye(3, dtype=np.float32)
            return

        self.t_real = (self.scale * self.tvec).astype(np.float32)
        self.plane_distance_cam = self.scale * self.plane_distance_unit
        self.plane_width_m = float(self.scale)
        self.plane_height_m = float(self.scale)
        plane_corners_m = np.array([
            [0, 0], [self.scale, 0],
            [self.scale, self.scale], [0, self.scale]
        ], dtype=np.float32)
        self.H_image_to_plane, _ = cv2.findHomography(
            self.corners_image, plane_corners_m, method=0
        )

    @property
    def is_ready(self) -> bool:
        return self.scale > 0.0

    def to_dict(self) -> dict:
        return {
            "K": self.K.tolist(),
            "rvec": self.rvec.tolist(),
            "tvec": self.tvec.tolist(),
            "scale": self.scale,
            "corners_image": self.corners_image.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SurfaceCalibration":
        return cls(
            K=np.array(data["K"], dtype=np.float32),
            rvec=np.array(data["rvec"], dtype=np.float32),
            tvec=np.array(data["tvec"], dtype=np.float32),
            scale=float(data["scale"]),
            corners_image=np.array(data["corners_image"], dtype=np.float32),
        )

    def save(self, path: Path | str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path | str) -> "SurfaceCalibration":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def image_to_plane(self, pts_image: np.ndarray) -> np.ndarray:
        """画像座標 -> 平面上のメートル座標 (scale>0). scale=0 では単位座標."""
        H = self.H_image_to_plane if self.is_ready else self.H_image_to_plane_unit
        scale = self.scale if self.is_ready else 1.0
        pts = np.array(pts_image, dtype=np.float32).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(pts, H)
        return projected.reshape(-1, 2)

    def camera_to_plane(self, X_cam: np.ndarray) -> tuple[np.ndarray, float]:
        """カメラ座標 -> 平面座標(x,y)と符号付き平面距離h.

        scale>0 の場合はメートル単位、scale=0 の場合は単位スケール.
        """
        X_cam = np.array(X_cam, dtype=np.float32).reshape(3)
        signed_dist = float(np.dot(self.plane_normal_cam, X_cam) - self.plane_distance_cam)
        X_proj_cam = X_cam - signed_dist * self.plane_normal_cam
        origin = self.t_real if self.is_ready else self.tvec
        X_plane = (self.R.T @ (X_proj_cam - origin)).astype(np.float32)
        return X_plane[:2], signed_dist


def _build_camera_matrix(width: int, height: int, horizontal_fov_deg: float) -> np.ndarray:
    f = (width / 2.0) / np.tan(np.deg2rad(horizontal_fov_deg) / 2.0)
    return np.array([
        [f, 0.0, width / 2.0],
        [0.0, f, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


def run_manual_corner_calibration(
    frame: np.ndarray,
    K: np.ndarray,
) -> SurfaceCalibration:
    """手動4隅指定 -> 単位スケールの平面較正."""
    calib_ui = ManualCalibrator()
    corners = calib_ui.run(frame)
    if corners is None:
        raise RuntimeError("Manual calibration cancelled")
    corners = order_points(corners)

    unit_obj = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]
    ], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(unit_obj, corners, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed for surface corners")

    return SurfaceCalibration(
        K=K,
        rvec=rvec,
        tvec=tvec,
        scale=0.0,
        corners_image=corners,
    )


def run_finger_touch_calibration(
    calib: SurfaceCalibration,
    finger_image_xy: tuple[float, float],
    finger_depth_m: float,
) -> SurfaceCalibration:
    """指タッチ較正: 指先画像位置と深度から実スケール係数を確定."""
    if finger_depth_m <= 0:
        raise ValueError("finger_depth_m must be positive")

    Kinv = np.linalg.inv(calib.K)
    uv1 = np.array([finger_image_xy[0], finger_image_xy[1], 1.0], dtype=np.float32)
    v = Kinv @ uv1

    n = calib.plane_normal_cam
    nt = calib.plane_distance_unit
    nv = float(np.dot(n, v))
    if abs(nv) < 1e-9:
        raise RuntimeError("Finger ray is parallel to surface")

    lambda_unit = nt / nv
    if lambda_unit <= 0:
        raise RuntimeError("Surface is behind the camera in unit scale")

    scale = finger_depth_m / lambda_unit
    if scale <= 0:
        raise RuntimeError("Computed scale is not positive")

    calib.scale = float(scale)
    calib._update_derived()
    return calib


def run_full_calibration(
    frame: np.ndarray,
    camera_profile,
) -> SurfaceCalibration:
    """4隅手動指定のみ. 指タッチ較正は別途 run_finger_touch_calibration で行う."""
    K = _build_camera_matrix(camera_profile.width, camera_profile.height, camera_profile.horizontal_fov_deg)
    return run_manual_corner_calibration(frame, K)
