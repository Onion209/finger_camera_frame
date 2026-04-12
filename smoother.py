"""Smoothing - giảm rung cho 4 điểm góc khung."""

import numpy as np
from collections import deque

from config import SMOOTHING_WINDOW


class PointSmoother:
    """Trung bình N frame gần nhất để giảm jitter cho 4 điểm góc."""

    def __init__(self, window: int = SMOOTHING_WINDOW) -> None:
        self._window = window
        self._history: deque[np.ndarray] = deque(maxlen=window)

    def smooth(self, points: list[tuple[int, int]]) -> list[tuple[int, int]]:
        pts_array = np.array(points, dtype=np.float32)
        self._history.append(pts_array)

        if len(self._history) < 2:
            return points

        avg = np.mean(np.array(list(self._history)), axis=0)
        return [(int(p[0]), int(p[1])) for p in avg]

    def reset(self) -> None:
        self._history.clear()
