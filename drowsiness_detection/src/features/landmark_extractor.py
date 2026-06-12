# src/features/landmark_extractor.py
import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Tuple

# MediaPipe FaceMesh landmark indices for each anatomical region
LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]   # P1..P6 (clockwise from lateral canthus)
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_IDX     = [61, 291, 13, 14, 17, 0]          # Corners + upper/lower lip
HEAD_POSE_IDX = [1, 152, 226, 446, 57, 287]        # 6 stable points for solvePnP

class LandmarkExtractor:
    """
    Thread-safe MediaPipe FaceMesh wrapper.
    Designed to run in the Consumer Thread (CPU side) while GPU runs inference.
    """

    def __init__(self, max_faces: int = 1, detection_confidence: float = 0.7):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,       # Video mode — tracks across frames
            max_num_faces=max_faces,
            refine_landmarks=True,         # Enables iris + precise lip landmarks
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=0.6
        )

    def process(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Returns (468, 2) array of pixel-space (x, y) coordinates, or None if no face detected.
        Pixel coordinates are more reliable than normalized coords for distance computations.
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            return None

        lm = results.multi_face_landmarks[0].landmark
        # Convert normalized [0,1] to pixel coordinates
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        return pts
