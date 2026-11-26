"""手のポーズ判定."""
from __future__ import annotations

import numpy as np

from src.tracking.hand_tracker import HandTracker


class PoseGestureDetector:
    """人差し指を伸ばした POINTING と、それ以外の NEUTRAL を判定."""

    INDEX_TIP_ID = HandTracker.INDEX_TIP_ID
    INDEX_MCP_ID = 5
    INDEX_PIP_ID = 6
    INDEX_DIP_ID = 7

    OTHER_FINGERS = [
        (9, 10, 11, 12),   # middle
        (13, 14, 15, 16),  # ring
        (17, 18, 19, 20),  # pinky
    ]

    def __init__(
        self,
        straightness_threshold: float = 0.85,
        curl_threshold: float = 0.60,
        debounce_frames: int = 3,
    ):
        self.straightness_threshold = straightness_threshold
        self.curl_threshold = curl_threshold
        self.debounce_frames = debounce_frames
        self._state = False
        self._counter = 0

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

    def detect(self, landmarks: dict[int, tuple], image_width: int, image_height: int) -> bool:
        """POINTING ポーズなら True を返す（デバウンス済み）."""
        if self.INDEX_TIP_ID not in landmarks or self.INDEX_MCP_ID not in landmarks:
            is_pointing = False
        else:
            index_ratio = self._finger_straightness(
                landmarks, self.INDEX_MCP_ID, self.INDEX_PIP_ID,
                self.INDEX_DIP_ID, self.INDEX_TIP_ID, image_width, image_height,
            )
            index_extended = index_ratio >= self.straightness_threshold

            other_curled_count = 0
            for mcp_id, pip_id, dip_id, tip_id in self.OTHER_FINGERS:
                ratio = self._finger_straightness(
                    landmarks, mcp_id, pip_id, dip_id, tip_id, image_width, image_height,
                )
                if ratio <= self.curl_threshold:
                    other_curled_count += 1

            # 人差し指伸び かつ 他3指のうち2本以上が曲がっている
            is_pointing = index_extended and (other_curled_count >= 2)

        # デバウンス
        if is_pointing:
            self._counter += 1
            if self._counter >= self.debounce_frames:
                self._state = True
        else:
            self._counter -= 1
            if self._counter <= -self.debounce_frames:
                self._state = False
                self._counter = 0

        return self._state

    def reset(self):
        self._state = False
        self._counter = 0
