# src/features/mar_calculator.py
import numpy as np

def compute_MAR(landmarks: np.ndarray, mouth_idx: list) -> float:
    """
    Compute Mouth Aspect Ratio from inner/outer lip landmarks.
    Used for primary heuristic yawn detection (when MAR > 0.6).
    """
    mouth_pts = landmarks[mouth_idx]
    
    # Vertical distances (approx)
    A = np.linalg.norm(mouth_pts[2] - mouth_pts[5])
    B = np.linalg.norm(mouth_pts[3] - mouth_pts[4])
    
    # Horizontal distance
    C = np.linalg.norm(mouth_pts[0] - mouth_pts[1])
    
    return (A + B) / (2.0 * C + 1e-6)
