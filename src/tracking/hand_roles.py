"""両手の役割割り当てとコントロールハンドの追跡 (design.md §7.3).

- 毎フレーム、指しポーズ(POINTING)確定の手をポインティングハンド、
  もう片方をコントロールハンドとする。
- 両手が同時に指しポーズの場合は役割判定不能(両方無効)、
  どちらも指しポーズでない場合は直前のコントロールハンドの指定を保持する。
- MediaPipe は手IDを返さないため、手首位置のフレーム間最近傍一致で
  同一手を追跡する。
- コントロールハンドの観測不能(検出欠損・役割判定不能)が
  control_lost_grace_frames を超えると前提喪失(control_lost)とする。
"""
from __future__ import annotations

from dataclasses import dataclass

from src.tracking.pose_gesture import HandPose, PoseGestureDetector

WRIST_ID = 0


@dataclass
class HandRoles:
    """1フレーム分の役割割り当て結果."""

    # ポインティングハンド(指しポーズ確定の手)。不在のフレームは None
    pointing_landmarks: dict[int, tuple] | None = None
    pointing_world: dict[int, tuple] | None = None
    pointing_metrics: dict[str, float] | None = None
    # コントロールハンドの確定ポーズ。観測不能なフレームは None(状態機械は保持)
    control_pose: HandPose | None = None
    control_landmarks: dict[int, tuple] | None = None
    control_present: bool = False
    control_metrics: dict[str, float] | None = None
    # コントロールハンドの同一性が変化したフレーム(状態機械を IDLE に戻す)
    control_reset: bool = False
    # コントロールハンドの前提喪失(途切れが猶予を超過)
    control_lost: bool = False


class _HandSlot:
    """同一手を追跡するスロット(ポーズ検出器と直近手首位置を保持)."""

    def __init__(self, detector: PoseGestureDetector):
        self.detector = detector
        self.last_wrist: tuple[float, float] | None = None
        self.missing_frames = 0


class HandRoleTracker:
    """2手を追跡し、ポインティングハンド/コントロールハンドを割り当てる."""

    def __init__(self, gesture_cfg: dict):
        self.grace_frames = int(gesture_cfg.get("control_lost_grace_frames", 3))
        self._slots = [
            _HandSlot(PoseGestureDetector.from_config(gesture_cfg))
            for _ in range(2)
        ]
        # 直前フレームでコントロールハンドに指定したスロット(役割判定不能時に保持)
        self._control_slot: int | None = None
        self._control_unseen = 0

    def reset(self):
        for slot in self._slots:
            slot.detector.reset()
            slot.last_wrist = None
            slot.missing_frames = 0
        self._control_slot = None
        self._control_unseen = 0

    @staticmethod
    def _wrist_dist2(last: tuple[float, float] | None, wrist: tuple[float, float] | None) -> float:
        if last is None or wrist is None:
            return float("inf")
        dx = last[0] - wrist[0]
        dy = last[1] - wrist[1]
        return dx * dx + dy * dy

    def _match_slots(self, detected: list[tuple]) -> dict[int, int]:
        """検出手をスロットへ最近傍割り当てし、{slot_idx: detected_idx} を返す."""
        if not detected:
            return {}
        slots = self._slots
        if len(detected) == 1:
            wrist = detected[0][2]
            best = min(
                range(len(slots)),
                key=lambda i: self._wrist_dist2(slots[i].last_wrist, wrist),
            )
            return {best: 0}
        # 2手: 2通りの割り当てのうち総距離が最小のものを採用
        perms = (
            {0: 0, 1: 1},
            {0: 1, 1: 0},
        )

        def cost(perm: dict[int, int]) -> float:
            return sum(
                self._wrist_dist2(slots[s].last_wrist, detected[d][2])
                for s, d in perm.items()
            )

        return dict(min(perms, key=cost))

    def update(self, hands: list[dict[int, tuple]], hands_world: list[dict[int, tuple]] | None = None) -> HandRoles:
        roles = HandRoles()
        detected = []
        for i, lm in enumerate(hands or []):
            world = hands_world[i] if hands_world and i < len(hands_world) else None
            wrist = lm.get(WRIST_ID)
            detected.append((
                lm,
                world,
                (float(wrist[0]), float(wrist[1])) if wrist is not None else None,
            ))

        assignment = self._match_slots(detected)
        poses: dict[int, HandPose] = {}
        det_by_slot: dict[int, tuple] = {}
        for slot_idx, det_idx in assignment.items():
            slot = self._slots[slot_idx]
            lm, world, wrist = detected[det_idx]
            poses[slot_idx] = slot.detector.detect(lm)
            slot.last_wrist = wrist
            slot.missing_frames = 0
            det_by_slot[slot_idx] = (lm, world)
        # 未割り当てスロットは欠損扱い(検出器の状態は猶予内で保持)
        for slot_idx, slot in enumerate(self._slots):
            if slot_idx not in poses:
                slot.missing_frames += 1
                if slot.missing_frames > self.grace_frames:
                    slot.detector.reset()
                    slot.last_wrist = None
                    slot.missing_frames = 0

        # 役割割り当て(毎フレーム・ポーズ判定, design.md §7.3)
        candidates = [i for i, p in poses.items() if p == HandPose.POINTING]
        if len(candidates) == 1:
            pointing_slot = candidates[0]
            others = [i for i in poses if i != pointing_slot]
            new_control: int | None = others[0] if others else None
        elif len(candidates) == 0:
            pointing_slot = None
            # 指しポーズの手がなければ直前のコントロールハンド指定を保持
            new_control = self._control_slot
        else:
            # 両方指しポーズ: 役割判定不能(両方無効)
            pointing_slot = None
            new_control = None

        roles.control_reset = (
            new_control is not None
            and self._control_slot is not None
            and new_control != self._control_slot
        )
        self._control_slot = new_control

        if pointing_slot is not None:
            lm, world = det_by_slot[pointing_slot]
            roles.pointing_landmarks = lm
            roles.pointing_world = world
            roles.pointing_metrics = self._slots[pointing_slot].detector.last_metrics

        if self._control_slot is not None:
            if self._control_slot in poses:
                roles.control_pose = poses[self._control_slot]
                roles.control_landmarks = det_by_slot[self._control_slot][0]
                roles.control_present = True
                roles.control_metrics = self._slots[self._control_slot].detector.last_metrics
                self._control_unseen = 0
            else:
                self._control_unseen += 1
        else:
            self._control_unseen += 1
        roles.control_lost = self._control_unseen > self.grace_frames
        return roles
