# src/features/perclos.py
from collections import deque
import time
from typing import Deque

class PERCLOSCalculator:
    """
    Percentage of Eye Closure (PERCLOS) over a rolling time window.
    Calculates the proportion of time the eyes are closed more than 80%.
    NHTSA defines true drowsiness as PERCLOS > 15% in a 1-minute window.
    """

    def __init__(self, window_seconds: int = 60, closure_threshold: float = 0.25):
        self.window_seconds = window_seconds
        self.closure_threshold = closure_threshold
        # Stores tuples of (timestamp, is_closed)
        self.history: Deque[tuple[float, bool]] = deque()

    def update(self, current_ear: float) -> float:
        """Add current frame to history and compute rolling PERCLOS percentage."""
        now = time.time()
        is_closed = current_ear < self.closure_threshold
        self.history.append((now, is_closed))

        # Evict old frames outside window
        while self.history and (now - self.history[0][0] > self.window_seconds):
            self.history.popleft()

        total_frames = len(self.history)
        if total_frames == 0:
            return 0.0

        closed_frames = sum(1 for _, closed in self.history if closed)
        return (closed_frames / total_frames) * 100.0

    @property
    def is_critical(self) -> bool:
        """Returns True if PERCLOS has crossed the 15% danger threshold."""
        # Note: in real use, cache the last PERCLOS calculation
        if not self.history: return False
        closed = sum(1 for _, c in self.history if c)
        return (closed / len(self.history) * 100.0) > 15.0
