import numpy as np

def compute_EAR(eye_points):
    """
    Computes Eye Aspect Ratio (EAR) given 6 points.
    Returns 0 if points are missing or invalid to prevent crash.
    """
    if eye_points is None or len(eye_points) < 6:
        return 0.0
        
    A = np.linalg.norm(eye_points[1] - eye_points[5])
    B = np.linalg.norm(eye_points[2] - eye_points[4])
    C = np.linalg.norm(eye_points[0] - eye_points[3])

    return (A + B) / (2.0 * C + 1e-6)
