"""インタラクション状態機械の単体テスト."""
from __future__ import annotations

import pytest

from src.interaction.interaction_detector import InteractionDetector, InteractionState


def _update_sequence(det, steps):
    state = InteractionState.IDLE
    for cursor_enabled, pointing, dist, cursor in steps:
        state = det.update(cursor_enabled, pointing, dist, cursor)
    return state


def test_idle_to_cursor():
    det = InteractionDetector(
        cursor_enable_m=0.30, click_on_m=0.05, click_off_m=0.08, debounce_frames=1
    )
    state = det.update(True, False, 0.20, (0.5, 0.5))
    assert state == InteractionState.CURSOR


def test_cursor_to_click():
    det = InteractionDetector(
        cursor_enable_m=0.30, click_on_m=0.05, click_off_m=0.08, debounce_frames=2
    )
    det.update(True, False, 0.20, (0.5, 0.5))   # IDLE -> CURSOR
    det.update(True, True, 0.03, (0.5, 0.5))    # CURSOR, count click
    det.update(True, True, 0.03, (0.5, 0.5))    # CURSOR -> CLICK
    state = det.update(True, True, 0.03, (0.5, 0.5))
    assert state == InteractionState.CLICK


def test_click_to_cursor():
    det = InteractionDetector(
        cursor_enable_m=0.30, click_on_m=0.05, click_off_m=0.08, debounce_frames=1
    )
    det.update(True, True, 0.03, (0.5, 0.5))
    state = det.update(True, False, 0.10, (0.5, 0.5))
    assert state == InteractionState.CURSOR


def test_click_to_drag():
    det = InteractionDetector(
        cursor_enable_m=0.30, click_on_m=0.05, click_off_m=0.08,
        debounce_frames=1, drag_threshold_norm=0.01
    )
    det.update(True, True, 0.03, (0.5, 0.5))    # IDLE -> CURSOR
    det.update(True, True, 0.03, (0.5, 0.5))    # CURSOR -> CLICK
    state = det.update(True, True, 0.03, (0.52, 0.5))  # CLICK -> DRAG
    assert state == InteractionState.DRAG


def test_cursor_disabled_when_far():
    det = InteractionDetector(
        cursor_enable_m=0.30, click_on_m=0.05, click_off_m=0.08, debounce_frames=1
    )
    det.update(True, False, 0.20, (0.5, 0.5))
    state = det.update(True, False, 0.40, (0.5, 0.5))
    assert state == InteractionState.IDLE


def test_cursor_not_shown_without_surface():
    det = InteractionDetector(
        cursor_enable_m=0.30, click_on_m=0.05, click_off_m=0.08, debounce_frames=1
    )
    state = det.update(False, False, None, None)
    assert state == InteractionState.IDLE
