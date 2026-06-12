from modules.face_detector import get_landmarks
from modules.eye_detector import compute_EAR
from modules.yawn_detector import YawnDetector
from modules.head_pose import estimate_head_pose
from modules.fusion import compute_drowsiness
import cv2
import torch

# Initialize singleton models for the pipeline
yawn_model = YawnDetector(model_path="models/yawn_model.pth")

def preprocess_for_yawn_model(frame):
    """
    Converts OpenCV BGR frame to the (1, C, H, W) Tensor expected by MobileNetV2.
    """
    if frame is None:
        return None
        
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224)) # Phase 10 requirement: 224x224
    
    # HWC to CHW / Normalize (0-1)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0)

def run_pipeline(frame):
    """
    Executes Phase 7 Inference Pipeline.
    Runs FaceMesh -> EAR -> MobileNet Yawn -> Head Pose -> Fusion.
    Returns (score, EAR, yawn_flag).
    """
    # 1. Face landmarks
    # Frame is natively BGR from OpenCV. FaceMesh internal takes RGB.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    landmarks = get_landmarks(rgb_frame)

    if landmarks is None:
        return 0.0, 0.0, 0 # No face, score 0
        
    # Phase 2: Exact EAR calculation mapping specific points
    left_eye = landmarks[[33, 160, 158, 133, 153, 144]]
    right_eye = landmarks[[362, 385, 387, 263, 373, 380]]
    EAR = (compute_EAR(left_eye) + compute_EAR(right_eye)) / 2.0

    # Phase 3: Yawn CNN (Runs with autocast inside predict)
    tensor_input = preprocess_for_yawn_model(frame)
    yawn = yawn_model.predict(tensor_input)

    # Phase 4: Head Pose
    head = estimate_head_pose(landmarks)

    # Phase 6: Fusion logic
    score = compute_drowsiness(EAR, yawn, head)

    return score, EAR, yawn
