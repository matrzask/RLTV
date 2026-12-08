"""Reward scaling shared by the curiosity methods."""

import math


class RewardScale:
    """Cumulative uncentered RMS, including the current collection-time bonus."""

    def __init__(self, floor, clip):
        self.floor, self.clip = floor, clip
        self.count = 0
        self.sum_squares = 0.0

    def transform(self, raw):
        if not math.isfinite(raw) or raw < 0:
            raise FloatingPointError("Intrinsic reward must be finite and nonnegative")
        self.count += 1
        self.sum_squares += raw * raw
        scale = max(math.sqrt(self.sum_squares / self.count), self.floor)
        normalized = raw / scale
        return min(normalized, self.clip), scale, normalized > self.clip
