"""EMA/カルマンフィルタによる平滑化."""
from __future__ import annotations

import numpy as np


class EMASmoother:
    """指数移動平均平滑化."""

    def __init__(self, alpha: float = 0.4):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha
        self._value: np.ndarray | None = None

    def update(self, value: tuple | list | np.ndarray) -> np.ndarray:
        v = np.array(value, dtype=np.float32)
        if self._value is None:
            self._value = v
        else:
            self._value = self.alpha * v + (1.0 - self.alpha) * self._value
        return self._value.copy()

    def reset(self):
        self._value = None

    @property
    def value(self) -> np.ndarray | None:
        return self._value.copy() if self._value is not None else None


class ScalarEMA:
    """スカラー用EMA."""

    def __init__(self, alpha: float = 0.3):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha
        self._value: float | None = None

    def update(self, value: float) -> float:
        if self._value is None:
            self._value = float(value)
        else:
            self._value = self.alpha * float(value) + (1.0 - self.alpha) * self._value
        return self._value

    def reset(self):
        self._value = None

    @property
    def value(self) -> float | None:
        return self._value
