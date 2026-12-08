"""ポーズ判定の単体テスト."""
from __future__ import annotations

from src.tracking.pose_gesture import HandPose, PoseGestureDetector


def _detector(**kwargs) -> PoseGestureDetector:
    params: dict = dict(
        straightness_threshold=0.85,
        curl_threshold=0.70,
        thumb_open_ratio=0.90,
        debounce_frames=1,
    )
    params.update(kwargs)
    return PoseGestureDetector(**params)


def _click_pose_landmarks():
    """人差し指・中指伸び、薬指・小指曲がり、親指閉じのランドマーク."""
    lm = {}
    # 手首
    lm[0] = (0.5, 0.7, 0.0)
    # 人差し指: まっすぐ上向き
    lm[5] = (0.5, 0.55, 0.0)
    lm[6] = (0.5, 0.45, -0.05)
    lm[7] = (0.5, 0.35, -0.10)
    lm[8] = (0.5, 0.25, -0.15)
    # 中指: まっすぐ上向き
    lm[9] = (0.55, 0.55, 0.0)
    lm[10] = (0.55, 0.43, -0.05)
    lm[11] = (0.55, 0.31, -0.10)
    lm[12] = (0.55, 0.20, -0.15)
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
    # 親指: 閉じている(先端4が人差し指MCP 5の近傍)
    lm[1] = (0.44, 0.68, 0.0)
    lm[2] = (0.45, 0.64, 0.0)
    lm[3] = (0.47, 0.60, 0.0)
    lm[4] = (0.48, 0.57, 0.0)
    return lm


def _thumb_resting_landmarks():
    """親指を添えた程度(開き比~0.74: 旧閾値0.70では誤ってドラッグ扱い)のランドマーク."""
    lm = _click_pose_landmarks()
    lm[1] = (0.40, 0.66, 0.0)
    lm[2] = (0.39, 0.63, 0.0)
    lm[3] = (0.38, 0.60, 0.0)
    lm[4] = (0.39, 0.57, 0.0)
    return lm


def _drag_pose_landmarks():
    """クリックポーズから親指だけ広げたランドマーク."""
    lm = _click_pose_landmarks()
    lm[1] = (0.36, 0.66, 0.0)
    lm[2] = (0.34, 0.63, 0.0)
    lm[3] = (0.33, 0.61, 0.0)
    lm[4] = (0.35, 0.60, 0.0)
    return lm


def _fist_landmarks():
    """握りこぶしのランドマーク."""
    lm = _click_pose_landmarks()
    # 人差し指も曲げる
    lm[6] = (0.50, 0.52, 0.0)
    lm[7] = (0.51, 0.50, 0.0)
    lm[8] = (0.52, 0.52, 0.0)
    # 中指も曲げる
    lm[10] = (0.55, 0.52, 0.0)
    lm[11] = (0.56, 0.50, 0.0)
    lm[12] = (0.56, 0.54, 0.0)
    return lm


def _index_only_landmarks():
    """人差し指だけ伸びた旧POINTING相当(中指が曲がっている)のランドマーク."""
    lm = _click_pose_landmarks()
    # 中指を曲げる
    lm[10] = (0.56, 0.50, 0.0)
    lm[11] = (0.57, 0.52, 0.0)
    lm[12] = (0.57, 0.56, 0.0)
    return lm


def test_click_pose():
    det = _detector()
    result = det.detect(_click_pose_landmarks(), 640, 480)
    assert result == HandPose.CLICK_POSE


def test_thumb_resting_is_click_pose():
    """親指を添えた程度の開き比(~0.74)はドラッグではなくクリックポーズ.

    初期実装は閾値0.70でドラッグと誤判定し、ARMEDに入れず
    クリック・ドラッグが無反応になる事象があった。
    """
    det = _detector()
    result = det.detect(_thumb_resting_landmarks(), 640, 480)
    assert result == HandPose.CLICK_POSE


def test_drag_pose():
    det = _detector()
    result = det.detect(_drag_pose_landmarks(), 640, 480)
    assert result == HandPose.DRAG_POSE


def test_fist_is_neutral():
    det = _detector()
    result = det.detect(_fist_landmarks(), 640, 480)
    assert result == HandPose.NEUTRAL


def test_index_only_is_neutral():
    """中指が曲がっていればクリックポーズではない."""
    det = _detector()
    result = det.detect(_index_only_landmarks(), 640, 480)
    assert result == HandPose.NEUTRAL


def test_missing_landmarks_is_neutral():
    det = _detector()
    result = det.detect({}, 640, 480)
    assert result == HandPose.NEUTRAL


def test_debounce():
    det = _detector(debounce_frames=3)
    assert det.detect(_click_pose_landmarks(), 640, 480) == HandPose.NEUTRAL
    assert det.detect(_click_pose_landmarks(), 640, 480) == HandPose.NEUTRAL
    assert det.detect(_click_pose_landmarks(), 640, 480) == HandPose.CLICK_POSE
    # 途切れるとカウントリセット
    assert det.detect(_fist_landmarks(), 640, 480) == HandPose.CLICK_POSE
    assert det.detect(_click_pose_landmarks(), 640, 480) == HandPose.CLICK_POSE
    assert det.detect(_fist_landmarks(), 640, 480) == HandPose.CLICK_POSE
    assert det.detect(_fist_landmarks(), 640, 480) == HandPose.CLICK_POSE
    assert det.detect(_fist_landmarks(), 640, 480) == HandPose.NEUTRAL


def test_debounce_interrupt_resets_counter():
    """切替途中で元のポーズに戻るとカウンタはリセットされ確定は先送りされる."""
    det = _detector(debounce_frames=3)
    det.detect(_click_pose_landmarks(), 640, 480)   # count 1
    det.detect(_fist_landmarks(), 640, 480)         # 中断: count reset
    det.detect(_click_pose_landmarks(), 640, 480)   # count 1
    det.detect(_click_pose_landmarks(), 640, 480)   # count 2
    assert det.detect(_click_pose_landmarks(), 640, 480) == HandPose.CLICK_POSE


def test_last_metrics_exposed_for_debug():
    det = _detector()
    det.detect(_click_pose_landmarks(), 640, 480)
    m = det.last_metrics
    assert m is not None
    assert m["index"] >= 0.85 and m["middle"] >= 0.85
    assert m["ring"] <= 0.70 and m["pinky"] <= 0.70
    assert 0.0 < m["thumb"] < 0.90
