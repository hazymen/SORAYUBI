"""カーソル/クリック/ドラッグのインタラクション状態機械."""
from __future__ import annotations

from enum import Enum, auto

import numpy as np


class InteractionState(Enum):
    IDLE = auto()
    CURSOR = auto()
    CLICK = auto()
    DRAG = auto()


class InteractionDetector:
    """距離閾値とポーズに基づく状態機械."""

    def __init__(
        self,
        cursor_enable_m: float,
        click_on_m: float,
        click_off_m: float,
        debounce_frames: int = 3,
        drag_threshold_norm: float = 0.01,
    ):
        self.cursor_enable_m = cursor_enable_m
        self.click_on_m = click_on_m
        self.click_off_m = click_off_m
        self.debounce_frames = debounce_frames
        self.drag_threshold_norm = drag_threshold_norm
        self.state = InteractionState.IDLE
        self._click_counter = 0
        self._release_counter = 0
        self._click_start_norm: tuple[float, float] | None = None

    def update(
        self,
        cursor_enabled: bool,
        pointing: bool,
        distance_plane_m: float | None,
        cursor_norm: tuple[float, float] | None,
    ) -> InteractionState:
        """1フレームの状態を更新."""
        if not cursor_enabled or distance_plane_m is None:
            self._counter = 0
            if self.state != InteractionState.IDLE:
                self.state = InteractionState.IDLE
                self._click_start_norm = None
            return self.state

        h = float(distance_plane_m)

        if self.state == InteractionState.IDLE:
            if h <= self.cursor_enable_m:
                self.state = InteractionState.CURSOR
                self._click_counter = 0
                self._release_counter = 0

        elif self.state == InteractionState.CURSOR:
            if h > self.cursor_enable_m:
                self._release_counter += 1
                if self._release_counter >= self.debounce_frames:
                    self.state = InteractionState.IDLE
                    self._release_counter = 0
                return self.state
            self._release_counter = 0
            if pointing and h <= self.click_on_m:
                self._click_counter += 1
                if self._click_counter >= self.debounce_frames:
                    self.state = InteractionState.CLICK
                    self._click_counter = 0
                    if cursor_norm is not None:
                        self._click_start_norm = cursor_norm
            else:
                self._click_counter = 0

        elif self.state == InteractionState.CLICK:
            if not pointing or h >= self.click_off_m:
                self._release_counter += 1
                if self._release_counter >= self.debounce_frames:
                    self.state = InteractionState.CURSOR
                    self._release_counter = 0
                    self._click_start_norm = None
                return self.state
            self._release_counter = 0
            if cursor_norm is not None and self._click_start_norm is not None:
                dx = cursor_norm[0] - self._click_start_norm[0]
                dy = cursor_norm[1] - self._click_start_norm[1]
                if np.hypot(dx, dy) >= self.drag_threshold_norm:
                    self.state = InteractionState.DRAG

        elif self.state == InteractionState.DRAG:
            if not pointing or h >= self.click_off_m:
                self._release_counter += 1
                if self._release_counter >= self.debounce_frames:
                    self.state = InteractionState.CURSOR
                    self._release_counter = 0
                    self._click_start_norm = None
            else:
                self._release_counter = 0

        return self.state

    def reset(self):
        self.state = InteractionState.IDLE
        self._click_counter = 0
        self._release_counter = 0
        self._click_start_norm = None
