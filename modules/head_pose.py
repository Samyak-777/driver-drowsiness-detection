import cv2
import numpy as np

def estimate_head_pose(landmarks):
    """
    Simplified pitch estimation using MediaPipe landmarks.
    """
    if landmarks is None or len(landmarks) < 153:
        return 0.0
        
    nose = landmarks[1]
    chin = landmarks[152]

    # Simple pitch distance (normalized relative to bounding frame)
    # Using raw y-coordinates difference assuming frame structure is consistent
    pitch = chin[1] - nose[1]
    return pitch
