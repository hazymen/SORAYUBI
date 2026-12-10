"""ポーズ判定の単体テスト."""
from __future__ import annotations

from src.tracking.pose_gesture import HandPose, PoseGestureDetector


def _detector(**kwargs) -> PoseGestureDetector:
    params: dict = dict(
        straightness_threshold=0.85,
        curl_threshold=0.70,
        debounce_frames=1,
    )
    params.update(kwargs)
    return PoseGestureDetector(**params)


def _pointing_landmarks():
    """指しポーズ: 人差し指・中指伸び、薬指・小指曲がり、親指閉じのランドマーク."""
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


def _open_landmarks():
    """パー: 4指すべて伸び、親指は閉じている(親指は判定外)."""
    lm = _pointing_landmarks()
    # 薬指を伸ばす
    lm[13] = (0.60, 0.55, 0.0)
    lm[14] = (0.60, 0.45, -0.05)
    lm[15] = (0.60, 0.35, -0.10)
    lm[16] = (0.60, 0.25, -0.15)
    # 小指を伸ばす
    lm[17] = (0.65, 0.55, 0.0)
    lm[18] = (0.65, 0.45, -0.05)
    lm[19] = (0.65, 0.35, -0.10)
    lm[20] = (0.65, 0.25, -0.15)
    return lm


def _fist_landmarks():
    """グー: 4指すべて曲がり."""
    lm = _pointing_landmarks()
    # 人差し指も曲げる
    lm[6] = (0.50, 0.52, 0.0)
    lm[7] = (0.51, 0.50, 0.0)
    lm[8] = (0.52, 0.52, 0.0)
    # 中指も曲げる
    lm[10] = (0.55, 0.52, 0.0)
    lm[11] = (0.56, 0.50, 0.0)
    lm[12] = (0.56, 0.54, 0.0)
    return lm


def _pointing_thumb_open_landmarks():
    """指しポーズで親指だけ開いたランドマーク(親指不問のため POINTING のまま)."""
    lm = _pointing_landmarks()
    lm[1] = (0.36, 0.66, 0.0)
    lm[2] = (0.34, 0.63, 0.0)
    lm[3] = (0.33, 0.61, 0.0)
    lm[4] = (0.35, 0.60, 0.0)
    return lm


def _half_open_landmarks():
    """中間ポーズ: 薬指だけ曲がり、他は伸びている状態."""
    lm = _open_landmarks()
    lm[13] = (0.60, 0.55, 0.0)
    lm[14] = (0.61, 0.50, 0.0)
    lm[15] = (0.62, 0.52, 0.0)
    lm[16] = (0.62, 0.56, 0.0)
    return lm


def _index_only_landmarks():
    """人差し指だけ伸びたポーズ(中指が曲がっている)は中間."""
    lm = _pointing_landmarks()
    # 中指を曲げる
    lm[10] = (0.56, 0.50, 0.0)
    lm[11] = (0.57, 0.52, 0.0)
    lm[12] = (0.57, 0.56, 0.0)
    return lm


def test_pointing_pose():
    det = _detector()
    result = det.detect(_pointing_landmarks())
    assert result == HandPose.POINTING


def test_pointing_ignores_thumb():
    """親指が開いていても閉じていても指しポーズとして認識する(親指不問)."""
    det = _detector()
    assert det.detect(_pointing_thumb_open_landmarks()) == HandPose.POINTING
    det.reset()
    assert det.detect(_pointing_landmarks()) == HandPose.POINTING


def test_open_pose():
    det = _detector()
    result = det.detect(_open_landmarks())
    assert result == HandPose.OPEN


def test_fist_pose():
    det = _detector()
    result = det.detect(_fist_landmarks())
    assert result == HandPose.FIST


def test_index_only_is_neutral():
    """中指が曲がっていればパーでも指しポーズでもグーでもない."""
    det = _detector()
    result = det.detect(_index_only_landmarks())
    assert result == HandPose.NEUTRAL


def test_half_open_is_neutral():
    """一部の指だけ曲がった中間ポーズは NEUTRAL."""
    det = _detector()
    result = det.detect(_half_open_landmarks())
    assert result == HandPose.NEUTRAL


def test_missing_landmarks_is_neutral():
    det = _detector()
    result = det.detect({})
    assert result == HandPose.NEUTRAL


def test_partial_missing_landmarks_is_neutral():
    """1指でもランドマーク欠損があれば NEUTRAL(欠損指を曲がりと誤判定しない)."""
    lm = _open_landmarks()
    del lm[19]
    det = _detector()
    result = det.detect(lm)
    assert result == HandPose.NEUTRAL


def test_ratio_median_suppresses_spike():
    """指ratioのmedianフィルタでジッタの瞬間飛びを吸収する.

    伸びた中指の直線性が瞬間的に落ちるフレームがあっても OPEN を維持する。
    持続する曲がりは吸収しない。
    """
    det = _detector(ratio_median_window=3)
    assert det.detect(_open_landmarks()) == HandPose.OPEN
    assert det.detect(_open_landmarks()) == HandPose.OPEN
    spiky = _open_landmarks()
    spiky[10] = (0.55, 0.52, 0.0)   # 中指だけ瞬間的に曲がったジッタ
    spiky[11] = (0.56, 0.50, 0.0)
    spiky[12] = (0.56, 0.54, 0.0)
    assert det.detect(spiky) == HandPose.OPEN   # 1フレームの飛びは吸収
    # 持続する曲がりは吸収されず NEUTRAL へ戻る
    assert det.detect(spiky) == HandPose.NEUTRAL


def test_debounce():
    det = _detector(debounce_frames=3)
    assert det.detect(_pointing_landmarks()) == HandPose.NEUTRAL
    assert det.detect(_pointing_landmarks()) == HandPose.NEUTRAL
    assert det.detect(_pointing_landmarks()) == HandPose.POINTING
    # 途切れるとカウントリセット
    assert det.detect(_fist_landmarks()) == HandPose.POINTING
    assert det.detect(_pointing_landmarks()) == HandPose.POINTING
    assert det.detect(_fist_landmarks()) == HandPose.POINTING
    assert det.detect(_fist_landmarks()) == HandPose.POINTING
    assert det.detect(_fist_landmarks()) == HandPose.FIST


def test_debounce_interrupt_resets_counter():
    """切替途中で元のポーズに戻るとカウンタはリセットされ確定は先送りされる."""
    det = _detector(debounce_frames=3, ratio_median_window=1)
    for _ in range(3):
        det.detect(_pointing_landmarks())          # POINTING 確立
    det.detect(_fist_landmarks())                  # count 1
    det.detect(_fist_landmarks())                  # count 2
    det.detect(_pointing_landmarks())              # 元のポーズに戻る: count reset
    det.detect(_fist_landmarks())                  # count 1
    assert det.detect(_fist_landmarks()) == HandPose.POINTING   # count 2、未確定
    assert det.detect(_fist_landmarks()) == HandPose.FIST       # count 3 で確定


def test_last_metrics_exposed_for_debug():
    det = _detector()
    det.detect(_pointing_landmarks())
    m = det.last_metrics
    assert m is not None
    assert m["index"] >= 0.85 and m["middle"] >= 0.85
    assert m["ring"] <= 0.70 and m["pinky"] <= 0.70


def test_reset():
    det = _detector(debounce_frames=3)
    det.detect(_pointing_landmarks())
    det.reset()
    assert det.detect(_pointing_landmarks()) == HandPose.NEUTRAL
