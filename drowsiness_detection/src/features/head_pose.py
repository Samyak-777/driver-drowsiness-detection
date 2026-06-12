# src/features/head_pose.py
import cv2
import numpy as np
from typing import Tuple

# Canonical 3D model of facial landmarks (generic human face, mm scale)
CANONICAL_3D = np.array([
    [0.0,    0.0,    0.0],    # Nose tip
    [0.0,  -330.0,  -65.0],  # Chin
    [-225.0, 170.0, -135.0], # Left eye corner
    [ 225.0, 170.0, -135.0], # Right eye corner
    [-150.0,-150.0, -125.0], # Left mouth corner
    [ 150.0,-150.0, -125.0]  # Right mouth corner
], dtype=np.float64)

def compute_head_pose(
    landmarks_2d: np.ndarray,
    frame_shape: Tuple[int, int]
) -> Tuple[float, float, float]:
    """
    Estimate head orientation using PnP (Perspective-n-Point) algorithm.
    Returns (pitch, yaw, roll) in degrees.

    Pitch: nodding up/down — dangerous when |pitch| > 15° sustained
    Yaw:   shaking left/right
    Roll:  tilting side to side
    """
    h, w = frame_shape

    # Camera intrinsic matrix (assuming no distortion for webcam)
    focal_length = w
    camera_matrix = np.array([
        [focal_length, 0,             w / 2],
        [0,            focal_length,  h / 2],
        [0,            0,             1    ]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # Use 6 stable landmarks for solvePnP
    pose_indices = [1, 152, 226, 446, 57, 287]  # MediaPipe indices
    img_pts = landmarks_2d[pose_indices].astype(np.float64)

    success, rotation_vec, _ = cv2.solvePnP(
        CANONICAL_3D,
        img_pts,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0, 0.0

    # Convert rotation vector to rotation matrix
    rmat, _ = cv2.Rodrigues(rotation_vec)

    # Extract Euler angles from rotation matrix
    pitch = np.degrees(np.arctan2(-rmat[2, 0],
                       np.sqrt(rmat[2, 1]**2 + rmat[2, 2]**2)))
    yaw   = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
    roll  = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))

    return pitch, yaw, roll
