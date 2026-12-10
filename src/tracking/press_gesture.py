"""押し込み動作(人差し指の関節屈曲角)の検出 (design.md §7.2)."""
from __future__ import annotations

import numpy as np

from src.interaction.smoother import ScalarEMA

WRIST_ID = 0
INDEX_MCP_ID = 5
INDEX_PIP_ID = 6
INDEX_DIP_ID = 7
INDEX_TIP_ID = 8


class PressDetector:
    """クリックポーズ中の人差し指の第1〜3関節の屈曲角合計から押し込みを判定.

    world landmarks(手中心原点・メートル)の人差し指ボーン
    手首(0)→MCP(5)→PIP(6)→DIP(7)→TIP(8) の MCP・PIP・DIP 各関節の屈曲角を
    合計し、ヒステリシス+デバウンスで判定する。角度はスケール不変のため
    距離推定(§6)に依存せず、手幅崩れ・深度誤差の影響を受けない。
    """

    def __init__(
        self,
        press_on_deg: float = 90.0,
        press_off_deg: float = 60.0,
        press_debounce_frames: int = 3,
        release_debounce_frames: int = 5,
        angle_alpha: float = 0.3,
    ):
        if not 0.0 <= press_off_deg < press_on_deg <= 270.0:
            raise ValueError("press thresholds must satisfy 0 <= press_off < press_on <= 270")
        self.press_on_deg = press_on_deg
        self.press_off_deg = press_off_deg
        self.press_debounce_frames = max(1, press_debounce_frames)
        self.release_debounce_frames = max(1, release_debounce_frames)
        self._angle_ema = ScalarEMA(alpha=angle_alpha)
        self.pressed = False
        # 表示用: 直近の関節屈曲角合計(deg)
        self.angle_deg: float | None = None
        self._on_counter = 0
        self._off_counter = 0

    @staticmethod
    def _joint_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float | None:
        """2ベクトル間の屈曲角(deg)。いずれかが零ベクトルなら None."""
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            return None
        cosang = float(np.dot(v1, v2)) / (n1 * n2)
        return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))

    @staticmethod
    def curl_deg(
        world_landmarks: dict[int, tuple] | None,
        finger_ids: tuple[int, int, int, int] = (
            INDEX_MCP_ID, INDEX_PIP_ID, INDEX_DIP_ID, INDEX_TIP_ID,
        ),
    ) -> float | None:
        """手指の第3(MCP)・第2(PIP)・第1(DIP)関節の屈曲角の合計(deg)を算出.

        finger_ids は (MCP, PIP, DIP, TIP) のランドマークID。MCP 関節角の
        基準方向には手首(0)を使う。指を伸ばした姿勢で 0deg 近く、
        各関節が曲がるほど増える。
        """
        if world_landmarks is None:
            return None
        mcp_id, pip_id, dip_id, tip_id = finger_ids
        ids = (WRIST_ID, mcp_id, pip_id, dip_id, tip_id)
        if not all(lid in world_landmarks for lid in ids):
            return None
        wrist = np.asarray(world_landmarks[WRIST_ID], dtype=float)
        mcp = np.asarray(world_landmarks[mcp_id], dtype=float)
        pip = np.asarray(world_landmarks[pip_id], dtype=float)
        dip = np.asarray(world_landmarks[dip_id], dtype=float)
        tip = np.asarray(world_landmarks[tip_id], dtype=float)
        a_mcp = PressDetector._joint_angle_deg(mcp - wrist, pip - mcp)
        a_pip = PressDetector._joint_angle_deg(pip - mcp, dip - pip)
        a_dip = PressDetector._joint_angle_deg(dip - pip, tip - dip)
        if a_mcp is None or a_pip is None or a_dip is None:
            return None
        return a_mcp + a_pip + a_dip

    def update(self, world_landmarks: dict[int, tuple] | None) -> bool:
        """押し込み判定を1フレーム更新し、押し込み状態を返す.

        クリックポーズ(ARMED)中のみ呼び出す前提。world landmarks が欠損した
        フレームは押し込みでない方向にカウントする。
        """
        angle = self.curl_deg(world_landmarks)
        if angle is None:
            self._miss_frame()
            return self.pressed

        angle = self._angle_ema.update(angle)
        self.angle_deg = angle

        if self.pressed:
            # 押し込み中: press_off_deg 以下へ戻すと解除
            if angle <= self.press_off_deg:
                self._off_counter += 1
                if self._off_counter >= self.release_debounce_frames:
                    self.pressed = False
                    self._off_counter = 0
            else:
                self._off_counter = 0
        else:
            if angle >= self.press_on_deg:
                self._on_counter += 1
                if self._on_counter >= self.press_debounce_frames:
                    self.pressed = True
                    self._on_counter = 0
            else:
                self._on_counter = 0
        return self.pressed

    def _miss_frame(self) -> None:
        """world landmarks 欠損フレームの処理(押し込みでない方向へカウント)."""
        if self.pressed:
            self._off_counter += 1
            if self._off_counter >= self.release_debounce_frames:
                self.pressed = False
                self._off_counter = 0
        else:
            self._on_counter = 0

    def reset(self):
        self._angle_ema.reset()
        self.pressed = False
        self.angle_deg = None
        self._on_counter = 0
        self._off_counter = 0
