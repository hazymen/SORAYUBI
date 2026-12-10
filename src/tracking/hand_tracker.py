"""MediaPipe HandLandmarker ラッパー."""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2

# MediaPipe 内部グラフの既知の無害警告(W0000 landmark_projection_calculator 等)の
# 抑制。import 前に設定する必要がある(効果はビルド依存、無効ならそのまま出る)。
os.environ.setdefault("GLOG_minloglevel", "2")

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


def _to_float(value, default: float = 1.0) -> float:
    """None や非数値を default にフォールバックして float 化."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


class HandTracker:
    """VIDEOモードの HandLandmarker ラッパー."""

    INDEX_TIP_ID = 8
    INDEX_MCP_ID = 5

    def __init__(self, model_path: Path | str, num_hands: int = 1):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(str(self.model_path))
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)
        self._timestamp_ms = 0

    def detect(self, frame: np.ndarray) -> tuple[list[dict[int, tuple]], list[dict[int, tuple]]]:
        """1フレーム分の手を検出.

        Args:
            frame: BGR画像 (H, W, 3).

        Returns:
            (hands, hands_world) のタプル。
            hands: 各手の landmark_id -> (x, y, z) の辞書のリスト（画像正規化座標）。
            hands_world: 各手の landmark_id -> (x, y, z) の辞書のリスト
              （手中心原点・メートルの world 座標。押し込み検出 §7.2 で使用）。
            検出なしの場合は空リスト。
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # タイムスタンプは実時間ベースの単調増加とする。
        # 固定ステップ(+33ms)の仮想クロックは実時間から乖離し、VIDEOモードの
        # グラフが散発的にスタール(検出呼び出しが戻らなくなる)事象の引き金になる。
        timestamp_ms = int(time.perf_counter() * 1000.0)
        if timestamp_ms <= self._timestamp_ms:
            timestamp_ms = self._timestamp_ms + 1
        self._timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        hands = [
            {idx: (lm.x, lm.y, lm.z) for idx, lm in enumerate(hand)}
            for hand in result.hand_landmarks
        ]
        hands_world = [
            {idx: (lm.x, lm.y, lm.z) for idx, lm in enumerate(hand)}
            for hand in result.hand_world_landmarks
        ]
        return hands, hands_world

    def close(self):
        self._landmarker.close()
