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
        width_alpha: float = 1.0,
        width_filter: str = "none",
        width_window: int = 1,
        width_outlier_ratio: float = 0.25,
        depth_min_m: float = 0.05,
        depth_max_m: float = 3.0,
        min_width_ratio: float = 0.012,
    ):
        self.calib = calibration
        self.palm_width_m = palm_width_m
        self._use_average_focal = use_average_focal
        self.fx = calibration.K[0, 0]
        self.fy = calibration.K[1, 1]
        self.focal = (self.fx + self.fy) / 2.0 if use_average_focal else self.fx
        self.width_alpha = width_alpha
        self.width_filter = width_filter.lower()
        self.width_window = max(1, width_window)
        self.width_outlier_ratio = width_outlier_ratio
        # 絶対深度のクランプ範囲(m): 手幅推定深度の暴発を抑える
        self.depth_min_m = depth_min_m
        self.depth_max_m = depth_max_m
        # 手幅ピクセルが画像幅のこの割合未満なら測定不能として推定を諦める
        self.min_width_ratio = min_width_ratio
        self._smoothed_l_px: float | None = None
        self._width_history: list[float] = []

    def _estimate_depth_and_width(
        self,
        landmarks: dict[int, tuple],
        image_width: int,
        image_height: int,
    ) -> tuple[float, float, float]:
        """深度 z と、平滑化前後の手幅ピクセルを返す."""
        if self.INDEX_MCP_ID not in landmarks or self.PINKY_MCP_ID not in landmarks:
            raise ValueError("Missing hand-width landmarks")
        mcp_norm = landmarks[self.INDEX_MCP_ID]
        pinky_norm = landmarks[self.PINKY_MCP_ID]
        u1 = mcp_norm[0] * image_width
        v1 = mcp_norm[1] * image_height
        u2 = pinky_norm[0] * image_width
        v2 = pinky_norm[1] * image_height
        raw_l_px = float(np.hypot(u1 - u2, v1 - v2))
        if raw_l_px < 1.0:
            raise ValueError("Hand width too small in image")
        # 手幅が画像幅に占める割合が小さすぎる場合は手がほぼ認識できていない
        # (遠すぎる・エッジオン・ランドマーク崩壊)ため深度推定を拒否する
        if raw_l_px < self.min_width_ratio * image_width:
            raise ValueError("Hand width unreliable for depth estimation")

        l_px = raw_l_px
        # 外れ値除去+追従制限: 中央値からの偏差を ±width_outlier_ratio に制限して採用.
        # 単一帧のグリッチは出力にほぼ反映されず、持続的な手幅変化(手の前後移動)は
        # 毎帧最大 ratio ずつ追従する.
        # (旧実装は偏差超過時に中央値をそのまま採用して履歴に戻していたため、
        #  急な手の移動後に中央値が更新されず深度が永久に固定される不具合があった)
        if self._width_history and self.width_outlier_ratio > 0.0:
            median_l = float(np.median(self._width_history))
            max_step = median_l * self.width_outlier_ratio
            deviation = l_px - median_l
            l_px = median_l + max(-max_step, min(max_step, deviation))

        # フィルタ適用
        if self.width_filter == "median" and self.width_window > 1:
            self._width_history.append(l_px)
            if len(self._width_history) > self.width_window:
                self._width_history.pop(0)
            l_px = float(np.median(self._width_history))
        elif self.width_alpha < 1.0:
            if self._smoothed_l_px is None:
                self._smoothed_l_px = l_px
            else:
                self._smoothed_l_px = self.width_alpha * l_px + (1.0 - self.width_alpha) * self._smoothed_l_px
            l_px = self._smoothed_l_px
        z = self.focal * self.palm_width_m / l_px
        # 深度を妥当な範囲にクランプ(手幅推定の暴発で距離表示が異常値になるのを防ぐ)
        z = min(max(z, self.depth_min_m), self.depth_max_m)
        return z, l_px, raw_l_px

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
                "l_px": float,                # 画像上の手幅ピクセル
            }
        """
        if self.INDEX_TIP_ID not in landmarks:
            return None

        try:
            z, l_px, raw_l_px = self._estimate_depth_and_width(landmarks, image_width, image_height)
        except ValueError:
            return None

        tip_norm = landmarks[self.INDEX_TIP_ID]
        u_tip = tip_norm[0] * image_width
        v_tip = tip_norm[1] * image_height

        Kinv = np.linalg.inv(self.calib.K)
        uv1 = np.array([u_tip, v_tip, 1.0], dtype=np.float32)
        ray_dir = Kinv @ uv1

        # カーソルはカメラから指先画素への光線と平面の交点（指し位置）を使用
        try:
            X_plane_xy, _ = self.calib.ray_to_plane(ray_dir)
        except RuntimeError:
            return None
        cursor_plane_m = (float(X_plane_xy[0]), float(X_plane_xy[1]))
        if self.calib.is_ready:
            nx = float(X_plane_xy[0] / self.calib.plane_width_m) if self.calib.plane_width_m > 0 else 0.0
            ny = float(X_plane_xy[1] / self.calib.plane_height_m) if self.calib.plane_height_m > 0 else 0.0
        else:
            # scale未確定時は単位スケールのまま利用
            nx = cursor_plane_m[0]
            ny = cursor_plane_m[1]

        # スケール確定済み & タッチ時の手幅が記録されていれば、
        # palm_width/focal に依存しない比率ベースで距離を推定（精度が高い）
        if self.calib.is_ready and self.calib.l_px_at_touch > 0.0 and l_px > 0.0:
            nv = float(np.dot(self.calib.plane_normal_cam, ray_dir))
            if abs(nv) > 1e-9:
                t_touch = self.calib.plane_distance_cam / nv
                # 距離は平面距離に対する手幅比から算出。
                # z 推定の物理的手がかり(focal×手幅 = タッチ時の平面距離×l_px_at_touch)
                # は不変のため、タッチ較正時の距離(touch_distance_m)を参照する。
                # これによりタッチ後に平面距離を変更(仮想平面の Up/Down 等)しても
                # 深度推定が平面距離に引きずられない。
                touch_d = (
                    self.calib.touch_distance_m
                    if self.calib.touch_distance_m > 0.0
                    else self.calib.plane_distance_cam
                )
                distance_plane = self.calib.plane_distance_cam - touch_d * (self.calib.l_px_at_touch / l_px)
                t_hover = t_touch - distance_plane / nv
                X_cam = t_hover * ray_dir
                X_cam = X_cam.astype(np.float32)
                depth_m = float(X_cam[2])
                distance_camera_m = float(np.linalg.norm(X_cam))
            else:
                # 光線が平面に平行な場合は絶対深度にフォールバック
                X_cam = (z * ray_dir).astype(np.float32)
                depth_m = float(z)
                distance_camera_m = float(np.linalg.norm(X_cam))
                _, distance_plane = self.calib.camera_to_plane(X_cam)
        else:
            # スケール未確定時は絶対深度（palm_width/focal 依存）
            X_cam = (z * ray_dir).astype(np.float32)
            depth_m = float(z)
            distance_camera_m = float(np.linalg.norm(X_cam))
            _, distance_plane = self.calib.camera_to_plane(X_cam)

        return {
            "tip_image": (float(u_tip), float(v_tip)),
            "cursor_plane_m": cursor_plane_m,
            "cursor_norm": (nx, ny),
            "X_cam": (float(X_cam[0]), float(X_cam[1]), float(X_cam[2])),
            "distance_camera_m": distance_camera_m,
            "distance_plane_m": float(distance_plane),
            "depth_m": depth_m,
            "l_px": float(raw_l_px),
            # 深度・距離計算に使用したフィルタ後の手幅（表示・検証用）
            "l_px_filtered": float(l_px),
        }

    def set_calibration(self, calibration: SurfaceCalibration) -> None:
        """平面較正を差し替える(実在平面⇔仮想平面のモード切替用).

        手幅フィルタの履歴(画像上の手幅に関する状態)は保持する.
        """
        self.calib = calibration
        self.fx = calibration.K[0, 0]
        self.fy = calibration.K[1, 1]
        self.focal = (self.fx + self.fy) / 2.0 if self._use_average_focal else self.fx

    def reset(self):
        self._smoothed_l_px = None
        self._width_history.clear()
