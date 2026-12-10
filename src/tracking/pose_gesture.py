"""手のポーズ判定."""
from __future__ import annotations

from collections import deque
from enum import Enum, auto

import numpy as np


class HandPose(Enum):
    """手のポーズ種別 (design.md §7.1)."""

    NEUTRAL = auto()
    POINTING = auto()  # 指しポーズ: 人差し指・中指伸び、薬指・小指曲がり(親指不問)
    OPEN = auto()      # パー: 4指すべて伸び(コントロールハンドのデフォルト)
    FIST = auto()      # グー: 4指すべて曲がり(クリック)


class PoseGestureDetector:
    """POINTING / OPEN / FIST / NEUTRAL の4ポーズを判定(1手につき1インスタンス)."""

    # (mcp, pip, dip, tip): 判定に使用する4指
    FINGERS = [
        (5, 6, 7, 8),    # index
        (9, 10, 11, 12),   # middle
        (13, 14, 15, 16),  # ring
        (17, 18, 19, 20),  # pinky
    ]

    def __init__(
        self,
        straightness_threshold: float = 0.85,
        curl_threshold: float = 0.75,
        debounce_frames: int = 3,
        ratio_median_window: int = 3,
    ):
        self.straightness_threshold = straightness_threshold
        self.curl_threshold = curl_threshold
        self.debounce_frames = debounce_frames
        # 指ratioの短期medianフィルタ窓。ランドマークのジッタによる瞬間飛び
        # (伸びた指の値が瞬間的に下がる/曲がった指が瞬間的に上がる)を打ち消す。
        self.ratio_median_window = max(1, int(ratio_median_window))
        self._ratio_history: deque = deque(maxlen=self.ratio_median_window)
        self._state = HandPose.NEUTRAL
        self._counter = 0
        # デバッグ表示用: 直近フレームの判定値(medianフィルタ後、design.md §9.1)
        self.last_metrics: dict[str, float] | None = None

    @classmethod
    def from_config(cls, gesture_cfg: dict) -> "PoseGestureDetector":
        return cls(
            straightness_threshold=gesture_cfg["straightness_threshold"],
            curl_threshold=gesture_cfg["curl_threshold"],
            debounce_frames=gesture_cfg.get("debounce_frames", 3),
            ratio_median_window=gesture_cfg.get("pose_median_window", 3),
        )

    @staticmethod
    def _finger_straightness(
        landmarks: dict[int, tuple],
        mcp_id: int,
        pip_id: int,
        dip_id: int,
        tip_id: int,
    ) -> float:
        """隣接関節ボーンの直線性 ratio = |TIP−MCP| / 関節和.

        landmarks は world(メートル)・画像正規化座標のいずれでもよく、
        比率のため座標系・スケールに依存しない。
        """
        if not all(lid in landmarks for lid in (mcp_id, pip_id, dip_id, tip_id)):
            return 0.0

        p_mcp = np.asarray(landmarks[mcp_id], dtype=float)
        p_pip = np.asarray(landmarks[pip_id], dtype=float)
        p_dip = np.asarray(landmarks[dip_id], dtype=float)
        p_tip = np.asarray(landmarks[tip_id], dtype=float)

        total_length = float(np.linalg.norm(p_tip - p_mcp))
        segment_sum = (
            float(np.linalg.norm(p_pip - p_mcp))
            + float(np.linalg.norm(p_dip - p_pip))
            + float(np.linalg.norm(p_tip - p_dip))
        )
        if segment_sum < 1e-9:
            return 0.0
        return total_length / segment_sum

    def _raw_pose(self, landmarks: dict[int, tuple]) -> HandPose:
        required = [lid for finger in self.FINGERS for lid in finger]
        if not all(lid in landmarks for lid in required):
            self.last_metrics = None
            self._ratio_history.clear()
            return HandPose.NEUTRAL

        ratios = tuple(
            self._finger_straightness(landmarks, *finger) for finger in self.FINGERS
        )
        # 直近 ratio_median_window フレームの中央値で判定(ジッタ対策)
        self._ratio_history.append(ratios)
        med = np.median(np.asarray(self._ratio_history), axis=0)
        index_ratio, middle_ratio, ring_ratio, pinky_ratio = (float(v) for v in med)
        self.last_metrics = {
            "index": index_ratio,
            "middle": middle_ratio,
            "ring": ring_ratio,
            "pinky": pinky_ratio,
        }

        # 親指は判定に含めない(パーで自然に開く/グーで横に張り出すため
        # 画像直線性判定が不安定、design.md §7.1)。
        if (
            index_ratio >= self.straightness_threshold
            and middle_ratio >= self.straightness_threshold
            and ring_ratio >= self.straightness_threshold
            and pinky_ratio >= self.straightness_threshold
        ):
            return HandPose.OPEN
        if (
            index_ratio <= self.curl_threshold
            and middle_ratio <= self.curl_threshold
            and ring_ratio <= self.curl_threshold
            and pinky_ratio <= self.curl_threshold
        ):
            return HandPose.FIST
        if (
            index_ratio >= self.straightness_threshold
            and middle_ratio >= self.straightness_threshold
            and ring_ratio <= self.curl_threshold
            and pinky_ratio <= self.curl_threshold
        ):
            return HandPose.POINTING
        return HandPose.NEUTRAL

    def detect(self, landmarks: dict[int, tuple]) -> HandPose:
        """デバウンス済みの確定ポーズを返す.

        生ポーズが現在の確定ポーズと異なるフレームを連続 debounce_frames 数えて
        切り替える（途切れたらカウントリセット、design.md §7.1）。
        """
        raw = self._raw_pose(landmarks)
        if raw == self._state:
            self._counter = 0
        else:
            self._counter += 1
            if self._counter >= self.debounce_frames:
                self._state = raw
                self._counter = 0
        return self._state

    def reset(self):
        self._state = HandPose.NEUTRAL
        self._counter = 0
        self._ratio_history.clear()
