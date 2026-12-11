"""カメラオープンタイムアウトの単体テスト(design.md §9)."""
from __future__ import annotations

import threading
import time

import src.tracking.capture_thread as capture_thread_module
from src.camera_manager import CameraProfile
from src.tracking.capture_thread import CaptureThread


def _profile(camera_id: int = 1) -> CameraProfile:
    return CameraProfile(
        camera_id=camera_id, name="test", width=640, height=480,
        fps=30, horizontal_fov_deg=60.0,
    )


def _wait_snapshot(cap: CaptureThread, timeout_s: float = 2.0):
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        snap = cap.snapshot
        if snap is not None:
            return snap
        time.sleep(0.01)
    return None


def test_open_timeout_publishes_error(monkeypatch):
    """オープンがタイムアウト内に完了しない場合、エラースナップショットを出して復帰する(§9)."""
    releases: list[bool] = []

    class DummyCap:
        def release(self):
            releases.append(True)

    def slow_open(profile):
        time.sleep(0.5)
        return DummyCap()

    monkeypatch.setattr(capture_thread_module, "open_camera", slow_open)
    cap = CaptureThread([_profile()], 0, open_timeout_s=0.2)
    cap.start()
    try:
        snap = _wait_snapshot(cap)
        assert snap is not None
        assert snap.camera_ready is False
        assert "タイムアウト" in snap.error
    finally:
        cap.stop()


def test_open_error_publishes_error(monkeypatch):
    """オープン失敗時はエラーメッセージ付きスナップショットを公開する(§9)."""

    def failing_open(profile):
        raise RuntimeError("boom")

    monkeypatch.setattr(capture_thread_module, "open_camera", failing_open)
    cap = CaptureThread([_profile()], 0, open_timeout_s=2.0)
    cap.start()
    try:
        snap = _wait_snapshot(cap)
        assert snap is not None
        assert snap.camera_ready is False
        assert "boom" in snap.error
    finally:
        cap.stop()


def test_open_retries_until_success(monkeypatch):
    """オープン失敗でも再試行し、開けた時点で撮像を再開する(§11.2)."""
    import numpy as np

    calls: list[int] = []

    class DummyCap:
        def release(self):
            pass

        def read(self):
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

    def flaky_open(profile):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("busy")
        return DummyCap()

    monkeypatch.setattr(capture_thread_module, "open_camera", flaky_open)
    cap = CaptureThread([_profile()], 0, open_timeout_s=2.0, open_retry_s=0.05)
    cap.start()
    try:
        deadline = time.perf_counter() + 2.0
        snap = None
        while time.perf_counter() < deadline:
            s = cap.snapshot
            if s is not None and s.camera_ready:
                snap = s
                break
            time.sleep(0.01)
        assert snap is not None
        assert len(calls) >= 3
    finally:
        cap.stop()


def test_late_open_is_released(monkeypatch):
    """タイムアウト後に遅れて開いたカメラは誰にも渡されず解放される(§9)."""
    releases: list[bool] = []

    class DummyCap:
        def release(self):
            releases.append(True)

    def slow_open(profile):
        time.sleep(0.5)
        return DummyCap()

    monkeypatch.setattr(capture_thread_module, "open_camera", slow_open)
    cap = CaptureThread([_profile()], 0, open_timeout_s=0.2)
    cap.start()
    try:
        snap = _wait_snapshot(cap)
        assert snap is not None and snap.camera_ready is False
        deadline = time.perf_counter() + 2.0
        while not releases and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert releases
    finally:
        cap.stop()


def test_stop_does_not_hang_on_open_thread(monkeypatch):
    """オープン待ちスレッドが残っていても stop() はタイムアウトで復帰する(§9)."""
    opened = threading.Event()

    class DummyCap:
        def release(self):
            pass

    def slow_open(profile):
        opened.wait(5.0)
        return DummyCap()

    monkeypatch.setattr(capture_thread_module, "open_camera", slow_open)
    cap = CaptureThread([_profile()], 0, open_timeout_s=0.2)
    cap.start()
    start = time.perf_counter()
    cap.stop(timeout=0.5)
    assert time.perf_counter() - start < 2.0
    assert cap.snapshot is not None
    assert cap.snapshot.camera_ready is False
