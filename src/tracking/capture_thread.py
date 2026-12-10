"""カメラ撮像スレッド (UIスレッド分離, design.md §11.2).

カメラ読み出しは散発的にブロックすることがあるためUI(Tk)スレッドで直接
呼ばず、専用スレッドが最新フレームをスナップショットとして公開する.
UIは参照置換で最新スナップショットのみを消費する.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from src.camera_manager import CameraProfile, open_camera


@dataclass
class FrameSnapshot:
    """撮像スレッドが公開する1フレーム(読み取り専用で利用)."""

    frame: np.ndarray           # 撮像フレーム(コピー)
    stamp: float                # 公開時刻(time.perf_counter 秒)
    camera_ready: bool = True   # カメラオープン済み
    error: str = ""             # カメラオープン失敗等のメッセージ


class CaptureThread:
    """バックグラウンドスレッドで cap.read() を実行する."""

    def __init__(self, profiles: list[CameraProfile], camera_index: int):
        self._profiles = profiles
        self._camera_index = camera_index
        self._stop_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot: FrameSnapshot | None = None

    @property
    def snapshot(self) -> FrameSnapshot | None:
        """最新フレームスナップショット(1件も無ければ None). 参照読み取りは原子的."""
        return self._snapshot

    @property
    def camera_index(self) -> int:
        return self._camera_index

    def start(self) -> None:
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="capture-thread")
        self._thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        """スレッドを停止する. 読み出しブロック中は期限切れ後に放棄する."""
        self._stop_flag.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        self._thread = None

    def _run(self) -> None:
        profile = self._profiles[self._camera_index % len(self._profiles)]
        try:
            cap = open_camera(profile)
        except Exception as e:  # noqa: BLE001
            self._snapshot = FrameSnapshot(
                frame=np.zeros((2, 2, 3), dtype=np.uint8),
                stamp=time.perf_counter(),
                camera_ready=False,
                error=f"カメラを開けません: id={profile.camera_id} ({profile.name})",
            )
            return
        try:
            while not self._stop_flag.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                # UI描画中のバッファ書き換えによる乱れを避けるため複製して公開する
                self._snapshot = FrameSnapshot(frame=frame.copy(), stamp=time.perf_counter())
        finally:
            cap.release()
