"""カメラ撮像スレッド (UIスレッド分離, design.md §11.2).

カメラ読み出しは散発的にブロックすることがあるためUI(Tk)スレッドで直接
呼ばず、専用スレッドが最新フレームをスナップショットとして公開する.
UIは参照置換で最新スナップショットのみを消費する.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.camera_manager import CameraProfile, open_camera


@dataclass
class FrameSnapshot:
    """撮像スレッドが公開する1フレーム(読み取り専用で利用)."""

    frame: np.ndarray           # 撮像フレーム(コピー)
    stamp: float                # 公開時刻(time.perf_counter 秒)
    camera_ready: bool = True   # カメラオープン済み
    error: str = ""             # カメラオープン失敗等のメッセージ


def open_camera_with_timeout(
    profile: CameraProfile, timeout_s: float,
) -> tuple[cv2.VideoCapture | None, str]:
    """タイムアウト付きでカメラを開く.

    Windows の MSMF バックエンドは未接続デバイスへのオープンで長時間ブロック
    するため、タイムアウト経過時は諦めてエラーを返す(§11 カメラ切替).
    Returns: (cap, error)。成功時 cap、失敗時 error メッセージ。
    """
    result: dict[str, object] = {}
    done = threading.Event()
    abandon = threading.Event()

    def _open() -> None:
        try:
            cap = open_camera(profile)
        except Exception as e:  # noqa: BLE001
            result["error"] = str(e)
            done.set()
            return
        if abandon.is_set():
            # タイムアウト済み: 誰も受け取らないため解放して終了
            cap.release()
            return
        result["cap"] = cap
        done.set()

    thread = threading.Thread(target=_open, daemon=True, name="camera-open")
    thread.start()
    done.wait(timeout_s)
    abandon.set()
    if "cap" in result:
        return result["cap"], ""  # type: ignore[return-value]
    if "error" in result:
        return None, str(result["error"])
    return None, (
        f"カメラを開けません(タイムアウト{timeout_s:.0f}秒): "
        f"id={profile.camera_id} ({profile.name})"
    )


class CaptureThread:
    """バックグラウンドスレッドで cap.read() を実行する."""

    def __init__(
        self,
        profiles: list[CameraProfile],
        camera_index: int,
        open_timeout_s: float = 3.0,
        open_retry_s: float = 2.0,
    ):
        self._profiles = profiles
        self._camera_index = camera_index
        self._open_timeout_s = open_timeout_s
        self._open_retry_s = open_retry_s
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
        # オープン失敗(タイムアウト/使用中)でも一定間隔で再試行し、カメラが
        # 利用可能になり次第自動復帰する(一度の失敗で黒画面固定を防ぐ, §11.2)
        cap: cv2.VideoCapture | None = None
        while not self._stop_flag.is_set():
            cap, error = open_camera_with_timeout(profile, self._open_timeout_s)
            if cap is not None:
                break
            self._snapshot = FrameSnapshot(
                frame=np.zeros((2, 2, 3), dtype=np.uint8),
                stamp=time.perf_counter(),
                camera_ready=False,
                error=error,
            )
            if self._stop_flag.wait(self._open_retry_s):
                return
        if cap is None:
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
