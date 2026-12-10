"""役割割り当て(HandRoleTracker)の単体テスト (design.md §7.3)."""
from __future__ import annotations

from src.tracking.hand_roles import HandRoleTracker
from src.tracking.pose_gesture import HandPose


def _base_hand(dx: float = 0.0) -> dict[int, tuple]:
    """指しポーズのランドマーク(x座標を dx だけ平行移動、手首は 0.5+dx)."""
    lm = {
        0: (0.5, 0.7, 0.0),
        5: (0.5, 0.55, 0.0), 6: (0.5, 0.45, -0.05), 7: (0.5, 0.35, -0.10), 8: (0.5, 0.25, -0.15),
        9: (0.55, 0.55, 0.0), 10: (0.55, 0.43, -0.05), 11: (0.55, 0.31, -0.10), 12: (0.55, 0.20, -0.15),
        13: (0.60, 0.55, 0.0), 14: (0.61, 0.50, 0.0), 15: (0.62, 0.52, 0.0), 16: (0.62, 0.56, 0.0),
        17: (0.65, 0.55, 0.0), 18: (0.66, 0.50, 0.0), 19: (0.67, 0.52, 0.0), 20: (0.67, 0.56, 0.0),
        1: (0.44, 0.68, 0.0), 2: (0.45, 0.64, 0.0), 3: (0.47, 0.60, 0.0), 4: (0.48, 0.57, 0.0),
    }
    return {k: (v[0] + dx, v[1], v[2]) for k, v in lm.items()}


def _straighten_finger(lm: dict[int, tuple], mcp: int) -> None:
    x, y, _ = lm[mcp]
    for j, dy in enumerate((0.10, 0.20, 0.30), start=1):
        lm[mcp + j] = (x, y - dy, 0.0)


def _curl_finger(lm: dict[int, tuple], mcp: int) -> None:
    x, y, _ = lm[mcp]
    lm[mcp + 1] = (x, y - 0.03, 0.0)
    lm[mcp + 2] = (x + 0.01, y - 0.05, 0.0)
    lm[mcp + 3] = (x + 0.02, y - 0.03, 0.0)


def _hand(pose: str, dx: float = 0.0) -> dict[int, tuple]:
    lm = _base_hand(dx)
    if pose == "open":
        _straighten_finger(lm, 13)
        _straighten_finger(lm, 17)
    elif pose == "fist":
        _curl_finger(lm, 5)
        _curl_finger(lm, 9)
    elif pose != "pointing":
        raise ValueError(f"unknown pose: {pose}")
    return lm


def _tracker(grace: int = 3) -> HandRoleTracker:
    """デバウンス1フレーム(即確定)の検出器を持つトラッカー."""
    cfg = {
        "straightness_threshold": 0.85,
        "curl_threshold": 0.70,
        "debounce_frames": 1,
        "pose_median_window": 1,
        "control_lost_grace_frames": grace,
    }
    return HandRoleTracker(cfg)


def test_pointing_hand_only():
    """指しポーズの手だけが映っていればポインティングのみ行う(コントロール不在)."""
    rt = _tracker()
    roles = rt.update([_hand("pointing", dx=-0.2)])
    assert roles.pointing_landmarks is not None
    assert roles.control_pose is None
    assert not roles.control_lost


def test_pointing_plus_open_assigns_control():
    """指しポーズの手をポインティング、もう片方をコントロールに割り当てる."""
    rt = _tracker()
    roles = rt.update([_hand("pointing", dx=-0.2), _hand("open", dx=0.2)])
    assert roles.pointing_landmarks is not None
    assert roles.control_pose == HandPose.OPEN
    assert roles.control_present
    assert roles.control_landmarks is not None


def test_both_pointing_is_invalid():
    """両手が同時に指しポーズなら役割判定不能(両方無効)."""
    rt = _tracker()
    roles = rt.update([_hand("pointing", dx=-0.2), _hand("pointing", dx=0.2)])
    assert roles.pointing_landmarks is None
    assert roles.control_pose is None


def test_neither_pointing_no_roles():
    """どちらも指しポーズでなければ役割なし(履歴がない場合)."""
    rt = _tracker()
    roles = rt.update([_hand("open", dx=-0.2), _hand("open", dx=0.2)])
    assert roles.pointing_landmarks is None
    assert roles.control_pose is None


def test_control_kept_when_pointing_relaxes():
    """ポインティングハンドが指しポーズを崩しても、コントロールハンド指定は保持される."""
    rt = _tracker()
    rt.update([_hand("pointing", dx=-0.2), _hand("open", dx=0.2)])
    roles = rt.update([_hand("open", dx=-0.2), _hand("open", dx=0.2)])
    assert roles.pointing_landmarks is None
    assert roles.control_pose == HandPose.OPEN


def test_control_missing_within_grace_then_lost():
    """コントロールハンドの欠損が猶予以内なら保持、超過で前提喪失."""
    rt = _tracker(grace=2)
    rt.update([_hand("pointing", dx=-0.2), _hand("open", dx=0.2)])
    roles = rt.update([_hand("pointing", dx=-0.2)])
    assert roles.control_pose is None
    assert not roles.control_lost
    roles = rt.update([_hand("pointing", dx=-0.2)])
    assert not roles.control_lost
    roles = rt.update([_hand("pointing", dx=-0.2)])
    assert roles.control_lost


def test_control_return_within_grace():
    """猶予内に再検出されればコントロールハンドの状態が継続する."""
    rt = _tracker(grace=3)
    rt.update([_hand("pointing", dx=-0.2), _hand("open", dx=0.2)])
    rt.update([_hand("pointing", dx=-0.2)])  # コントロール1フレーム欠損
    roles = rt.update([_hand("pointing", dx=-0.2), _hand("fist", dx=0.2)])
    assert roles.control_pose == HandPose.FIST
    assert not roles.control_lost


def test_matching_survives_order_swap():
    """検出順序が入れ替わっても手首位置の近傍一致で同一手を追跡する."""
    rt = _tracker()
    roles = rt.update([_hand("pointing", dx=-0.2), _hand("open", dx=0.2)])
    assert roles.control_pose == HandPose.OPEN
    roles = rt.update([_hand("open", dx=0.2), _hand("pointing", dx=-0.2)])
    assert roles.pointing_landmarks is not None
    assert roles.control_pose == HandPose.OPEN
    # 左手(指し)と右手(コントロール)の対応が保持される
    assert roles.pointing_landmarks[0][0] < 0.5
    assert roles.control_landmarks[0][0] > 0.5


def test_control_reset_on_role_swap():
    """旧コントロールハンドが指しポーズになると役割が入れ替わり、状態機械はリセット要求を出す."""
    rt = _tracker()
    rt.update([_hand("pointing", dx=-0.2), _hand("open", dx=0.2)])
    roles = rt.update([_hand("open", dx=-0.2), _hand("pointing", dx=0.2)])
    assert roles.pointing_landmarks is not None
    assert roles.control_pose == HandPose.OPEN
    assert roles.control_reset


def test_grace_zero_loses_on_single_missing_frame():
    """grace=0 なら1フレームの欠損でも前提喪失(厳格設定)."""
    rt = _tracker(grace=0)
    rt.update([_hand("pointing", dx=-0.2), _hand("open", dx=0.2)])
    roles = rt.update([_hand("pointing", dx=-0.2)])
    assert roles.control_lost


def test_reset_clears_roles():
    rt = _tracker()
    rt.update([_hand("pointing", dx=-0.2), _hand("open", dx=0.2)])
    rt.reset()
    roles = rt.update([_hand("open", dx=-0.2), _hand("open", dx=0.2)])
    assert roles.pointing_landmarks is None
    assert roles.control_pose is None
