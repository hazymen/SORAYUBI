"""カメラ管理の単体テスト."""
from __future__ import annotations

import pytest

from src.camera_manager import CameraManager, CameraProfile, load_camera_profiles


def test_camera_profile_from_dict():
    data = {
        "id": 1,
        "name": "TestCam",
        "width": 640,
        "height": 480,
        "fps": 30,
        "horizontal_fov_deg": 70.0,
    }
    p = CameraProfile.from_dict(data)
    assert p.camera_id == 1
    assert p.name == "TestCam"
    assert p.width == 640
    assert p.horizontal_fov_deg == 70.0


def test_load_camera_profiles_new_format():
    config = {
        "cameras": [
            {"id": 0, "name": "A", "width": 640, "height": 480, "fps": 30, "horizontal_fov_deg": 60.0},
            {"id": 2, "name": "B", "width": 1280, "height": 720, "fps": 30, "horizontal_fov_deg": 70.0},
        ],
        "camera_index": 1,
    }
    profiles = load_camera_profiles(config)
    assert len(profiles) == 2
    assert profiles[1].camera_id == 2


def test_load_camera_profiles_legacy_format():
    config = {
        "camera": {
            "id": 0, "width": 640, "height": 480, "fps": 30, "horizontal_fov_deg": 60.0
        }
    }
    profiles = load_camera_profiles(config)
    assert len(profiles) == 1
    assert profiles[0].camera_id == 0


def test_camera_manager_indexing():
    profiles = [
        CameraProfile(0, "A", 640, 480, 30, 60.0),
        CameraProfile(1, "B", 640, 480, 30, 60.0),
        CameraProfile(2, "C", 640, 480, 30, 60.0),
    ]
    mgr = CameraManager(profiles, start_index=1)
    assert mgr.current_profile.camera_id == 1
    p = mgr.next_camera()
    assert p.camera_id == 2
    assert mgr.current_profile.camera_id == 2
    mgr.next_camera()
    assert mgr.current_profile.camera_id == 0
    mgr.switch_to(5)
    assert mgr.current_profile.camera_id == 2


def test_calibration_path():
    from pathlib import Path
    profiles = [CameraProfile(3, "A", 640, 480, 30, 60.0)]
    mgr = CameraManager(profiles, 0)
    p = mgr.get_calibration_path("calibration.json")
    assert p == Path("calibration_camera3.json")
    p2 = mgr.get_calibration_path(Path("data/calib.json"))
    assert p2.name == "calib_camera3.json"


def test_empty_profiles():
    mgr = CameraManager([], 0)
    with pytest.raises(RuntimeError):
        mgr.switch_to(0)
