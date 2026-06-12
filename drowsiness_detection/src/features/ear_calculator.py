# src/features/ear_calculator.py
import numpy as np

def compute_EAR(eye_pts: np.ndarray) -> float:
    """
    Compute Eye Aspect Ratio from 6 eye landmark coordinates.
    eye_pts: (6, 2) array ordered [P1, P2, P3, P4, P5, P6]
    """
    # Vertical distances (two pairs of opposing eyelid points)
    A = np.linalg.norm(eye_pts[1] - eye_pts[5])  # P2 - P6
    B = np.linalg.norm(eye_pts[2] - eye_pts[4])  # P3 - P5

    # Horizontal distance (corner to corner)
    C = np.linalg.norm(eye_pts[0] - eye_pts[3])  # P1 - P4

    # Prevent division by zero for degenerate face detections
    return (A + B) / (2.0 * C + 1e-6)

def compute_avg_EAR(landmarks: np.ndarray, left_idx: list, right_idx: list) -> float:
    """Average EAR across both eyes — more robust than single-eye measurement."""
    left_pts  = landmarks[left_idx]
    right_pts = landmarks[right_idx]
    return (compute_EAR(left_pts) + compute_EAR(right_pts)) / 2.0
