# src/utils/personalization.py
import numpy as np

class PersonalizedThresholds:
    """
    Per-driver EAR Calibration (Personalization).
    A 30-second calibration phase at the start of each driving session
    measures the driver's personal baseline EAR and adjusts all thresholds accordingly.
    """
    def __init__(self, calibration_seconds: int = 30, fps: int = 30):
        self.n_frames = calibration_seconds * fps
        self.ear_samples = []
        self.calibrated = False
        self.ear_threshold = 0.25 # Default

    def collect(self, ear: float) -> bool:
        if not self.calibrated:
            self.ear_samples.append(ear)
            if len(self.ear_samples) >= self.n_frames:
                baseline = np.mean(self.ear_samples)
                std      = np.std(self.ear_samples)
                # Threshold = baseline - 2.5 standard deviations (statistically rare closure)
                self.ear_threshold = max(0.15, baseline - 2.5 * std)
                self.calibrated = True
                return True  # Signal: calibration complete
        return False
