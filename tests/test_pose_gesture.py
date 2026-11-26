"""ポーズ判定の単体テスト."""
from __future__ import annotations

import numpy as np

from src.tracking.pose_gesture import PoseGestureDetector


def _pointing_landmarks():
    """人差し指伸び、他指曲がりのランドマーク."""
    lm = {}
    # 手首
    lm[0] = (0.5, 0.7, 0.0)
    # 人差し指: まっすぐ上向き
    lm[5] = (0.5, 0.55, 0.0)
    lm[6] = (0.5, 0.45, -0.05)
    lm[7] = (0.5, 0.35, -0.10)
    lm[8] = (0.5, 0.25, -0.15)
    # 中指: しっかり曲がり（TIPがPIPより下）
    lm[9] = (0.55, 0.55, 0.0)
    lm[10] = (0.56, 0.50, 0.0)
    lm[11] = (0.57, 0.52, 0.0)
    lm[12] = (0.57, 0.56, 0.0)
    # 薬指: しっかり曲がり
    lm[13] = (0.60, 0.55, 0.0)
    lm[14] = (0.61, 0.50, 0.0)
    lm[15] = (0.62, 0.52, 0.0)
    lm[16] = (0.62, 0.56, 0.0)
    # 小指: しっかり曲がり
    lm[17] = (0.65, 0.55, 0.0)
    lm[18] = (0.66, 0.50, 0.0)
    lm[19] = (0.67, 0.52, 0.0)
    lm[20] = (0.67, 0.56, 0.0)
    return lm


def _fist_landmarks():
    """握りこぶしのランドマーク."""
    lm = _pointing_landmarks()
    # 人差し指も曲げる
    lm[6] = (0.50, 0.52, 0.0)
    lm[7] = (0.51, 0.50, 0.0)
    lm[8] = (0.52, 0.52, 0.0)
    return lm


def test_pointing():
    det = PoseGestureDetector(straightness_threshold=0.85, curl_threshold=0.60, debounce_frames=1)
    for _ in range(3):
        result = det.detect(_pointing_landmarks(), 640, 480)
    assert result is True


def test_fist():
    det = PoseGestureDetector(straightness_threshold=0.85, curl_threshold=0.60, debounce_frames=1)
    for _ in range(3):
        result = det.detect(_fist_landmarks(), 640, 480)
    assert result is False


def test_debounce():
    det = PoseGestureDetector(straightness_threshold=0.85, curl_threshold=0.60, debounce_frames=3)
    assert det.detect(_pointing_landmarks(), 640, 480) is False
    assert det.detect(_pointing_landmarks(), 640, 480) is False
    assert det.detect(_pointing_landmarks(), 640, 480) is True
