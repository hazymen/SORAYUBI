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
    # 指タッチ較正時の手幅ピクセル（比率ベース距離推定用）
    l_px_at_touch: float = 0.0
    # 指タッチ較正時に推定した手の実幅(m)。0=未推定。
    # 絶対深度推定(仮想平面モード等)の精度向上に使用する。
    palm_width_m_est: float = 0.0
    # タッチ較正が行われた時点の平面距離(m)。0=未記録(現在の平面距離を参照距離とする)。
    # 仮想平面モードのZキー較正で記録される。比率ベース距離推定の物理的手がかり
    # (focal×手幅 = タッチ時平面距離×l_px_at_touch)は不変のため、
    # タッチ後に平面距離を変更(Up/Down)しても z 推定が歪まないようにするのに必要。
    touch_distance_m: float = 0.0
    # 単位スケール時の平面サイズ(正方形平面は(1,1)、矩形は実辺長を指定)
    plane_size_unit: tuple[float, float] = (1.0, 1.0)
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
            # 単位スケール: 平面は tvec 位置にあり、距離も単位距離
            self.plane_distance_cam = self.plane_distance_unit
            self.plane_width_m = 0.0
            self.plane_height_m = 0.0
            self.t_real = self.tvec.copy()
            self.H_image_to_plane = np.eye(3, dtype=np.float32)
            return

        self.t_real = (self.scale * self.tvec).astype(np.float32)
        self.plane_distance_cam = self.scale * self.plane_distance_unit
        self.plane_width_m = float(self.scale * self.plane_size_unit[0])
        self.plane_height_m = float(self.scale * self.plane_size_unit[1])
        plane_corners_m = np.array([
            [0, 0], [self.plane_width_m, 0],
            [self.plane_width_m, self.plane_height_m], [0, self.plane_height_m]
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
            "l_px_at_touch": self.l_px_at_touch,
            "palm_width_m_est": self.palm_width_m_est,
            "plane_size_unit": [self.plane_size_unit[0], self.plane_size_unit[1]],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SurfaceCalibration":
        return cls(
            K=np.array(data["K"], dtype=np.float32),
            rvec=np.array(data["rvec"], dtype=np.float32),
            tvec=np.array(data["tvec"], dtype=np.float32),
            scale=float(data["scale"]),
            corners_image=np.array(data["corners_image"], dtype=np.float32),
            l_px_at_touch=float(data.get("l_px_at_touch", 0.0)),
            palm_width_m_est=float(data.get("palm_width_m_est", 0.0)),
            plane_size_unit=tuple(data.get("plane_size_unit", (1.0, 1.0))),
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
        距離はカメラ側（手前）を正とする.
        """
        X_cam = np.array(X_cam, dtype=np.float32).reshape(3)
        signed_dist = float(self.plane_distance_cam - np.dot(self.plane_normal_cam, X_cam))
        X_proj_cam = X_cam + signed_dist * self.plane_normal_cam
        origin = self.t_real if self.is_ready else self.tvec
        X_plane = (self.R.T @ (X_proj_cam - origin)).astype(np.float32)
        return X_plane[:2], signed_dist

    def ray_to_plane(self, ray_dir: np.ndarray) -> tuple[np.ndarray, float]:
        """カメラ原点から ray_dir 方向への光線と平面の交点を平面座標(x,y)で返す.

        Returns:
            (X_plane_xy, t): 平面座標と、光線上の交点までのスカラー倍率.
        """
        ray_dir = np.array(ray_dir, dtype=np.float32).reshape(3)
        nv = float(np.dot(self.plane_normal_cam, ray_dir))
        if abs(nv) < 1e-9:
            raise RuntimeError("Ray is parallel to surface")
        t = self.plane_distance_cam / nv
        if t <= 0:
            raise RuntimeError("Surface is behind the camera")
        X_cam = t * ray_dir
        origin = self.t_real if self.is_ready else self.tvec
        X_plane = (self.R.T @ (X_cam - origin)).astype(np.float32)
        return X_plane[:2], t


def _build_camera_matrix(width: int, height: int, horizontal_fov_deg: float) -> np.ndarray:
    f = (width / 2.0) / np.tan(np.deg2rad(horizontal_fov_deg) / 2.0)
    return np.array([
        [f, 0.0, width / 2.0],
        [0.0, f, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


def _solve_unit_pose(
    corners_image: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """4隅画像座標から単位正方形の姿勢(rvec, tvec)を復元.

    正面平行に近い四角形では IPPE の2解の再投影誤差がほぼ等しくなり、
    OpenCV が反転解(大きく傾いた解)を返すことがある.
    そのため誤差が近似している場合は、回転角が小さい(正面平行に近い)解を
    選択する. 明らかに傾いた平面では誤差差が十分に開くため誤差最小の解を選ぶ.
    """
    unit_obj = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]
    ], dtype=np.float32)
    retval, rvecs, tvecs, reproj = cv2.solvePnPGeneric(
        unit_obj, corners_image, K, None, flags=cv2.SOLVEPNP_IPPE
    )
    if not retval or len(rvecs) == 0:
        raise RuntimeError("solvePnP failed for surface corners")

    idx = 0
    if len(rvecs) > 1:
        errors = np.asarray(reproj, dtype=np.float64).ravel()
        if errors.size >= 2:
            e0, e1 = float(errors[0]), float(errors[1])
            if e1 <= e0 * 1.05:
                norms = [
                    float(np.linalg.norm(np.asarray(r, dtype=np.float64).reshape(3)))
                    for r in rvecs[:2]
                ]
                idx = int(np.argmin(norms))

    rvec = np.asarray(rvecs[idx], dtype=np.float32).reshape(3)
    tvec = np.asarray(tvecs[idx], dtype=np.float32).reshape(3)
    return rvec, tvec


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

    rvec, tvec = _solve_unit_pose(corners, K)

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
    camera_profile=None,
    K: np.ndarray | None = None,
) -> SurfaceCalibration:
    """4隅手動指定のみ. 指タッチ較正は別途 run_finger_touch_calibration で行う.

    Args:
        frame: 較正用フレーム.
        camera_profile: FOV から K を構築する場合に指定.
        K: 既存のカメラ行列. 指定時は camera_profile を無視.
    """
    if K is None:
        if camera_profile is None:
            raise ValueError("Either camera_profile or K must be provided")
        K = _build_camera_matrix(camera_profile.width, camera_profile.height, camera_profile.horizontal_fov_deg)
    return run_manual_corner_calibration(frame, K)


def set_scale_from_measured_distance(
    calib: SurfaceCalibration,
    measured_distance_m: float,
) -> SurfaceCalibration:
    """実測したカメラ〜平面距離からスケールを直接設定.

    Args:
        calib: 4隅指定済みの単位スケール較正.
        measured_distance_m: メートル棒/巻尺等で測定した平面までの垂線距離.

    Returns:
        scale が設定された SurfaceCalibration.
    """
    if measured_distance_m <= 0:
        raise ValueError("measured_distance_m must be positive")
    if calib.plane_distance_unit <= 0:
        raise RuntimeError("Invalid unit plane distance")

    scale = measured_distance_m / calib.plane_distance_unit
    calib.scale = float(scale)
    calib._update_derived()
    return calib


def build_virtual_plane_calibration(
    K: np.ndarray,
    image_width: int,
    image_height: int,
    distance_m: float,
) -> SurfaceCalibration:
    """カメラ正面(光軸に垂直)・指定距離の仮想平面(空中平面)を構築.

    画像全体を平面領域とみなし、指定距離でのFOV一杯のサイズ
    (幅 = image_width × d / fx, 高さ = image_height × d / fy)とする.
    正面平行な矩形に対するPnPは反転解の曖昧性があるため、解析的に姿勢を
    構築する(単位距離1、原点=画像左上隅の光線との交点).

    実在平面の4隅指定・タッチ較正は不要で、距離指定だけで完結する.
    l_px_at_touch は 0 で返るため、main.py の Z キー仮想平面較正
    (手の現在距離を平面距離に設定し、同時に l_px_at_touch / touch_distance_m を
    記録する)を実行するまで、指先〜平面距離は絶対深度モード(手幅仮定)で推定される.

    Args:
        K: カメラ内部行列.
        image_width: 画像幅(px).
        image_height: 画像高さ(px).
        distance_m: カメラから仮想平面までの垂線距離(絶対値, m).

    Returns:
        実スケール確定済み(scale>0)の SurfaceCalibration.
    """
    if distance_m <= 0:
        raise ValueError("distance_m must be positive")

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    if fx <= 0 or fy <= 0:
        raise ValueError("Invalid camera matrix focal lengths")

    corners_image = np.array([
        [0, 0], [image_width, 0],
        [image_width, image_height], [0, image_height],
    ], dtype=np.float32)

    # 単位距離1の正面平行平面: 原点(画像左上)は tvec=(−cx/fx, −cy/fy, 1),
    # 単位サイズは (w/fx, h/fy) [m]. scale = distance_m で実距離になる.
    rvec = np.zeros(3, dtype=np.float32)
    tvec = np.array([-cx / fx, -cy / fy, 1.0], dtype=np.float32)
    plane_size_unit = (image_width / fx, image_height / fy)

    return SurfaceCalibration(
        K=K,
        rvec=rvec,
        tvec=tvec,
        scale=float(distance_m),
        corners_image=corners_image,
        plane_size_unit=plane_size_unit,
    )


def estimate_palm_width_at_touch(
    calib: SurfaceCalibration,
    tip_image_xy: tuple[float, float],
    l_px: float,
    use_average_focal: bool = True,
) -> float:
    """指が平面上にあると仮定して、手の実幅（palm_width_m）を推定.

    Args:
        calib: スケール確定済みの SurfaceCalibration.
        tip_image_xy: 指先の画像座標 (u, v).
        l_px: 画像上の手幅ピクセル（landmark 5〜17）.
        use_average_focal: True の場合 fx と fy の平均を使用.

    Returns:
        推定された palm_width_m.
    """
    if l_px <= 0:
        raise ValueError("l_px must be positive")
    if not calib.is_ready:
        raise RuntimeError("Calibration scale not set")

    focal = (calib.K[0, 0] + calib.K[1, 1]) / 2.0 if use_average_focal else calib.K[0, 0]
    Kinv = np.linalg.inv(calib.K)
    uv1 = np.array([tip_image_xy[0], tip_image_xy[1], 1.0], dtype=np.float32)
    ray_dir = Kinv @ uv1
    nv = float(np.dot(calib.plane_normal_cam, ray_dir))
    if abs(nv) < 1e-9:
        raise RuntimeError("Finger ray is parallel to surface")
    t = calib.plane_distance_cam / nv
    if t <= 0:
        raise RuntimeError("Surface is behind the camera")
    actual_depth_m = t * float(np.linalg.norm(ray_dir))
    return actual_depth_m * l_px / focal
