"""手のポーズ判定."""
from __future__ import annotations

from enum import Enum, auto

import numpy as np

from src.tracking.hand_tracker import HandTracker


class HandPose(Enum):
    """手のポーズ種別 (design.md §7.1)."""

    NEUTRAL = auto()
    CLICK_POSE = auto()
    DRAG_POSE = auto()


class PoseGestureDetector:
    """CLICK_POSE / DRAG_POSE / NEUTRAL の3ポーズを判定."""

    INDEX_TIP_ID = HandTracker.INDEX_TIP_ID
    INDEX_MCP_ID = 5
    INDEX_PIP_ID = 6
    INDEX_DIP_ID = 7

    THUMB_TIP_ID = 4
    PINKY_MCP_ID = 17

    # (mcp, pip, dip, tip): 人差し指・中指は伸び、薬指・小指は曲がり判定に使用
    FINGERS = [
        (5, 6, 7, 8),    # index
        (9, 10, 11, 12),   # middle
        (13, 14, 15, 16),  # ring
        (17, 18, 19, 20),  # pinky
    ]

    def __init__(
        self,
        straightness_threshold: float = 0.85,
        curl_threshold: float = 0.70,
        thumb_open_ratio: float = 0.90,
        debounce_frames: int = 3,
    ):
        self.straightness_threshold = straightness_threshold
        self.curl_threshold = curl_threshold
        self.thumb_open_ratio = thumb_open_ratio
        self.debounce_frames = debounce_frames
        self._state = HandPose.NEUTRAL
        self._counter = 0
        # デバッグ表示用: 直近フレームの判定生値(design.md §9.1)
        self.last_metrics: dict[str, float] | None = None

    @staticmethod
    def _finger_straightness(
        landmarks: dict[int, tuple],
        mcp_id: int,
        pip_id: int,
        dip_id: int,
        tip_id: int,
        image_width: int,
        image_height: int,
    ) -> float:
        def px(lid: int):
            lm = landmarks[lid]
            return np.array([lm[0] * image_width, lm[1] * image_height], dtype=np.float32)

        if not all(lid in landmarks for lid in (mcp_id, pip_id, dip_id, tip_id)):
            return 0.0

        p_mcp = px(mcp_id)
        p_pip = px(pip_id)
        p_dip = px(dip_id)
        p_tip = px(tip_id)

        total_length = float(np.linalg.norm(p_tip - p_mcp))
        segment_sum = (
            float(np.linalg.norm(p_pip - p_mcp))
            + float(np.linalg.norm(p_dip - p_pip))
            + float(np.linalg.norm(p_tip - p_dip))
        )
        if segment_sum < 1.0:
            return 0.0
        return total_length / segment_sum

    def _thumb_ratio(
        self,
        landmarks: dict[int, tuple],
        image_width: int,
        image_height: int,
    ) -> float | None:
        """親指の開き比: 親指先端(4)〜人差し指MCP(5)距離 / 手幅(5〜17)."""
        if not all(lid in landmarks for lid in (self.THUMB_TIP_ID, self.INDEX_MCP_ID, self.PINKY_MCP_ID)):
            return None

        def px(lid: int):
            lm = landmarks[lid]
            return np.array([lm[0] * image_width, lm[1] * image_height], dtype=np.float32)

        thumb_tip = px(self.THUMB_TIP_ID)
        index_mcp = px(self.INDEX_MCP_ID)
        pinky_mcp = px(self.PINKY_MCP_ID)
        palm_scale = float(np.linalg.norm(index_mcp - pinky_mcp))
        if palm_scale < 1.0:
            return None
        return float(np.linalg.norm(thumb_tip - index_mcp)) / palm_scale

    def _raw_pose(
        self,
        landmarks: dict[int, tuple],
        image_width: int,
        image_height: int,
    ) -> HandPose:
        if self.INDEX_TIP_ID not in landmarks or self.INDEX_MCP_ID not in landmarks:
            self.last_metrics = None
            return HandPose.NEUTRAL

        index_ratio = self._finger_straightness(
            landmarks, 5, 6, 7, 8, image_width, image_height,
        )
        middle_ratio = self._finger_straightness(
            landmarks, 9, 10, 11, 12, image_width, image_height,
        )
        ring_ratio = self._finger_straightness(
            landmarks, 13, 14, 15, 16, image_width, image_height,
        )
        pinky_ratio = self._finger_straightness(
            landmarks, 17, 18, 19, 20, image_width, image_height,
        )
        thumb_ratio = self._thumb_ratio(landmarks, image_width, image_height)
        self.last_metrics = {
            "index": index_ratio,
            "middle": middle_ratio,
            "ring": ring_ratio,
            "pinky": pinky_ratio,
            "thumb": thumb_ratio if thumb_ratio is not None else 0.0,
        }

        # 人差し指・中指伸び かつ 薬指・小指曲がり がポーズの前提。
        # 親指は判定に含めない(添え程度の開きでもクリックポーズ扱い、§7.1)。
        base_pose = (
            index_ratio >= self.straightness_threshold
            and middle_ratio >= self.straightness_threshold
            and ring_ratio <= self.curl_threshold
            and pinky_ratio <= self.curl_threshold
        )
        if not base_pose:
            return HandPose.NEUTRAL
        # 親指を明確に開いた場合のみドラッグポーズ
        if thumb_ratio is not None and thumb_ratio >= self.thumb_open_ratio:
            return HandPose.DRAG_POSE
        return HandPose.CLICK_POSE

    def detect(
        self,
        landmarks: dict[int, tuple],
        image_width: int,
        image_height: int,
    ) -> HandPose:
        """デバウンス済みの確定ポーズを返す.

        生ポーズが現在の確定ポーズと異なるフレームを連続 debounce_frames 数えて
        切り替える（途切れたらカウントリセット、design.md §7.1）。
        """
        raw = self._raw_pose(landmarks, image_width, image_height)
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
