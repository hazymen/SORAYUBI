"""押し込み動作(手のピッチ角変化)の検出 (design.md §7.2)."""
from __future__ import annotations

import numpy as np

from src.interaction.smoother import ScalarEMA

WRIST_ID = 0
MIDDLE_MCP_ID = 9


class PressDetector:
    """クリックポーズ中の手の前後傾き(ピッチ角)から押し込みを判定.

    world landmarks(手中心原点・メートル)の手首(0)→中指MCP(9)ベクトルから
    ピッチ角を算出し、基準角からの偏差をヒステリシス+デバウンスで判定する。
    距離推定(§6)に依存しないため、手の傾きによる手幅崩れ・深度誤差の影響を受けない。
    """

    def __init__(
        self,
        press_on_deg: float = 12.0,
        press_off_deg: float = 6.0,
        press_debounce_frames: int = 3,
        release_debounce_frames: int = 5,
        pitch_alpha: float = 0.3,
        reference_adapt_rate: float = 0.05,
    ):
        if not 0.0 <= press_off_deg < press_on_deg <= 180.0:
            raise ValueError("press thresholds must satisfy 0 <= press_off < press_on <= 180")
        self.press_on_deg = press_on_deg
        self.press_off_deg = press_off_deg
        self.press_debounce_frames = max(1, press_debounce_frames)
        self.release_debounce_frames = max(1, release_debounce_frames)
        self.reference_adapt_rate = reference_adapt_rate
        self._delta_ema = ScalarEMA(alpha=pitch_alpha)
        self._reference_deg: float | None = None
        self.pressed = False
        # 表示用: 直近の基準角からの偏差(deg)
        self.delta_deg: float | None = None
        self._on_counter = 0
        self._off_counter = 0

    @staticmethod
    def _wrap_deg(angle: float) -> float:
        """角度差を [-180, 180) に折り返す."""
        return (angle + 180.0) % 360.0 - 180.0

    @staticmethod
    def pitch_deg(world_landmarks: dict[int, tuple] | None) -> float | None:
        """手首(0)→中指MCP(9)ベクトルのピッチ角(deg)を算出.

        手面が像面に平行で手指が上向きのとき 0deg、手首を支点に手指を奥へ
        傾けると角度が増える。手指下向き姿勢でも ±180deg 境界を跨ぐ回転は
        偏差の折り返し補正(_wrap_deg)で追える。
        """
        if world_landmarks is None:
            return None
        if WRIST_ID not in world_landmarks or MIDDLE_MCP_ID not in world_landmarks:
            return None
        wrist = world_landmarks[WRIST_ID]
        mcp = world_landmarks[MIDDLE_MCP_ID]
        dz = float(mcp[2]) - float(wrist[2])
        dy = float(mcp[1]) - float(wrist[1])
        if abs(dz) < 1e-9 and abs(dy) < 1e-9:
            return None
        return float(np.degrees(np.arctan2(dz, -dy)))

    def update(self, world_landmarks: dict[int, tuple] | None) -> bool:
        """押し込み判定を1フレーム更新し、押し込み状態を返す.

        クリックポーズ(ARMED)中のみ呼び出す前提。CLICK_POSE 確立後の最初の
        有効サンプルで基準角を取得する。world landmarks が欠損したフレームは
        押し込みでない方向にカウントする。
        """
        pitch = self.pitch_deg(world_landmarks)
        if pitch is None:
            self._miss_frame()
            return self.pressed

        if self._reference_deg is None:
            self._reference_deg = pitch
        raw_delta = self._wrap_deg(pitch - self._reference_deg)
        delta = self._delta_ema.update(raw_delta)
        self.delta_deg = delta

        if self.pressed:
            # 押し込み中は基準角を凍結し、戻しのみ判定
            if delta <= self.press_off_deg:
                self._off_counter += 1
                if self._off_counter >= self.release_debounce_frames:
                    self.pressed = False
                    self._off_counter = 0
            else:
                self._off_counter = 0
        else:
            if delta >= self.press_on_deg:
                self._on_counter += 1
                if self._on_counter >= self.press_debounce_frames:
                    self.pressed = True
                    self._on_counter = 0
            else:
                self._on_counter = 0
                if self.reference_adapt_rate > 0.0 and delta <= self.press_off_deg:
                    # 基準角の追従は「明確に静止しているとき」に限定する。
                    # press_off〜press_on の帯で追従すると、ゆっくり押し込んでも
                    # 基準が追従してしまいONにならない(design.md §7.2)。
                    self._reference_deg = self._wrap_deg(
                        self._reference_deg + self.reference_adapt_rate * delta
                    )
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
        self._delta_ema.reset()
        self._reference_deg = None
        self.pressed = False
        self.delta_deg = None
        self._on_counter = 0
        self._off_counter = 0
