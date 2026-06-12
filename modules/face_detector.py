import mediapipe as mp
import numpy as np

mp_face = mp.solutions.face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

def get_landmarks(frame):
    """
    Processes an RGB frame to return the 468 landmark points safely formatted.
    """
    results = mp_face.process(frame)
    if results.multi_face_landmarks:
        h, w = frame.shape[:2]
        # Convert normalized coordinates [0,1] to pixel scale coordinates for linalg.norm
        lm = results.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        return pts
    return None
