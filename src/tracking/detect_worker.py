"""手検出をUIスレッドから分離するワーカースレッド (design.md §11.2).

mediapipe の検出呼び出し(HandTracker.detect)は散発的に長時間ブロックすることがあり、
UIスレッドで呼び出すとウィンドウ全体が「応答なし」になる。検出をワーカースレッドへ
分離し、UIスレッドは最新スナップショットの参照置換のみを消費する。

UIスレッドはカメラ撮像を行い submit() で最新フレームを渡す。ワーカーは常に
最新フレームのみを処理し(未処理フレームは破棄)、結果をスナップショットとして公開する。
検出が長時間ブロックした場合は UI 側の監視により stop()+start() で
トラッカーを再生成する(ブロック中のスレッドは放棄されるが、カメラはUIスレッド
所有のため再生成時のカメラ競合は発生しない).

スナップショット・ペンディングフレームは参照の原子的読み書きで共有するため排他制御は不要.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.tracking.hand_tracker import HandTracker


@dataclass
class DetectSnapshot:
    """ワーカーが公開する1フレーム分の検出結果(読み取り専用で利用)."""

    frame: np.ndarray                       # 検出対象フレーム(ワーカーがコピーしたもの)
    hands: list[dict[int, tuple]] = field(default_factory=list)
    hands_world: list[dict[int, tuple]] = field(default_factory=list)
    stamp: float = 0.0                      # 公開時刻(time.perf_counter 秒)
    fps: float = 0.0                        # ワーカーの処理周波数


class DetectWorker:
    """バックグラウンドスレッドで HandTracker.detect を実行する."""

    def __init__(self, model_path: Path, num_hands: int):
        self._model_path = model_path
        self._num_hands = num_hands
        self._pending: np.ndarray | None = None
        self._snapshot: DetectSnapshot | None = None
        self._stop_flag = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def snapshot(self) -> DetectSnapshot | None:
        """最新スナップショット(1件も無ければ None). 参照読み取りは原子的."""
        return self._snapshot

    def start(self) -> None:
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="detect-worker")
        self._thread.start()

    def stop(self, timeout: float = 0.5) -> None:
        """ワーカーを停止する. 検出ブロック中は期限切れ後にスレッドを放棄する."""
        self._stop_flag.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        self._thread = None

    def submit(self, frame: np.ndarray) -> None:
        """UIスレッドから最新フレームを渡す(未処理の前フレームは破棄される)."""
        if not self._stop_flag.is_set():
            self._pending = frame

    def _run(self) -> None:
        tracker = HandTracker(self._model_path, num_hands=self._num_hands)
        fps = 0.0
        frame_count = 0
        fps_update_time = time.perf_counter()
        try:
            while not self._stop_flag.is_set():
                frame = self._pending
                self._pending = None
                if frame is None:
                    time.sleep(0.004)
                    continue
                # UIスレッドが参照する撮像バッファの書き換え影響を避けるため検出前に複製する
                frame = frame.copy()
                hands, hands_world = tracker.detect(frame)
                now = time.perf_counter()
                frame_count += 1
                if now - fps_update_time >= 1.0:
                    fps = frame_count / (now - fps_update_time)
                    frame_count = 0
                    fps_update_time = now
                self._snapshot = DetectSnapshot(
                    frame=frame,
                    hands=hands,
                    hands_world=hands_world,
                    stamp=now,
                    fps=fps,
                )
        finally:
            tracker.close()
