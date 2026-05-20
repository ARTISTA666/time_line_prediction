import numpy as np
from collections import deque

class DriftDetector:
    """
    Concept drift detector using sliding window error monitoring.

    Triggers adaptation when recent prediction error significantly
    exceeds the baseline error.
    """

    def __init__(self, window_size=120, threshold=2.0, baseline=0.0):
        self.window_size = window_size
        self.threshold = threshold
        self.baseline = baseline
        self.error_buffer = deque(maxlen=window_size)

    def set_baseline(self, baseline: float):
        self.baseline = baseline

    def update(self, pred: float, true: float) -> bool:
        """
        Update detector with a new prediction-observation pair.
        Returns True if drift is detected.
        """
        error = (pred - true) ** 2
        self.error_buffer.append(error)

        if len(self.error_buffer) < self.window_size:
            return False

        current_mse = np.mean(self.error_buffer)
        return current_mse > self.baseline * self.threshold

    def reset(self):
        self.error_buffer.clear()

    @property
    def current_error(self) -> float:
        if not self.error_buffer:
            return 0.0
        return float(np.mean(self.error_buffer))
