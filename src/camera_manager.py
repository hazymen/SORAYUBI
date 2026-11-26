"""カメラの列挙・切り替え管理."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass
class CameraProfile:
    """カメラ設定プロファイル."""

    camera_id: int
    name: str
    width: int
    height: int
    fps: int
    horizontal_fov_deg: float

    @classmethod
    def from_dict(cls, data: dict) -> "CameraProfile":
        return cls(
            camera_id=int(data["id"]),
            name=str(data.get("name", f"camera_{data['id']}")),
            width=int(data["width"]),
            height=int(data["height"]),
            fps=int(data["fps"]),
            horizontal_fov_deg=float(data["horizontal_fov_deg"]),
        )


def load_camera_profiles(config: dict) -> list[CameraProfile]:
    """設定からカメラプロファイル一覧を取得 (旧形式も対応)."""
    if "cameras" in config and isinstance(config["cameras"], list):
        return [CameraProfile.from_dict(c) for c in config["cameras"]]
    # 旧形式の単一カメラ設定
    if "camera" in config:
        c = config["camera"]
        return [CameraProfile.from_dict({
            "id": c["id"],
            "name": c.get("name", f"camera_{c['id']}"),
            "width": c["width"],
            "height": c["height"],
            "fps": c["fps"],
            "horizontal_fov_deg": c["horizontal_fov_deg"],
        })]
    raise ValueError("No camera configuration found")


def enumerate_available_cameras(max_id: int = 10) -> list[int]:
    """0〜max_id までのカメラを簡易列挙し、開けるIDのリストを返す."""
    available = []
    for cam_id in range(max_id + 1):
        cap = cv2.VideoCapture(cam_id)
        if cap.isOpened():
            available.append(cam_id)
        cap.release()
    return available


def open_camera(profile: CameraProfile) -> cv2.VideoCapture:
    """プロファイルに従ってカメラを開く."""
    cap = cv2.VideoCapture(profile.camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, profile.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, profile.height)
    cap.set(cv2.CAP_PROP_FPS, profile.fps)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {profile.camera_id} ({profile.name})")
    return cap


class CameraManager:
    """複数カメラの切り替え管理."""

    def __init__(self, profiles: list[CameraProfile], start_index: int = 0):
        self.profiles = profiles
        self.index = start_index % len(profiles) if profiles else 0
        self.cap: cv2.VideoCapture | None = None

    @property
    def current_profile(self) -> CameraProfile:
        return self.profiles[self.index]

    def start(self) -> cv2.VideoCapture:
        """現在のカメラを開く."""
        self.release()
        self.cap = open_camera(self.current_profile)
        return self.cap

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def switch_to(self, index: int) -> CameraProfile:
        """指定インデックスのカメラに切り替え(カメラは開かない)."""
        if not self.profiles:
            raise RuntimeError("No camera profiles configured")
        self.index = index % len(self.profiles)
        return self.current_profile

    def next_camera(self) -> CameraProfile:
        """次のカメラインデックスに切り替え(カメラは開かない)."""
        new_index = (self.index + 1) % len(self.profiles)
        return self.switch_to(new_index)

    def get_calibration_path(self, base_path: Path | str) -> Path:
        """現在のカメラ用のキャリブレーションファイルパスを取得."""
        base = Path(base_path)
        suffix = base.suffix
        stem = base.stem
        return base.with_name(f"{stem}_camera{self.current_profile.camera_id}{suffix}")
