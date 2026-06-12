# src/inference/real_time_engine.py
import cv2
import torch
import threading
import queue
import numpy as np
from collections import deque
from torch.amp import autocast
from typing import Optional
from torchvision import transforms

from src.features.landmark_extractor import LandmarkExtractor, LEFT_EYE_IDX, RIGHT_EYE_IDX, MOUTH_IDX
from src.features.ear_calculator import compute_avg_EAR
from src.features.mar_calculator import compute_MAR
from src.features.perclos import PERCLOSCalculator
from src.features.head_pose import compute_head_pose
from src.models.mobilevit_gru import MobileViT_AttentionGRU

class DrowsinessDetectionEngine:
    """
    Production real-time inference engine.
    Separates I/O-bound frame capture (Producer) from compute-bound inference (Consumer)
    to achieve 30+ FPS on RTX 3050 despite Python's GIL.
    """

    # Alert thresholds — calibrate per driver in production
    EAR_ALERT_THRESHOLD = 0.25
    EAR_ALERT_FRAMES    = 15     # 0.5 seconds at 30 FPS
    MAR_YAWN_THRESHOLD  = 0.60
    MAR_YAWN_FRAMES     = 45     # 1.5 seconds at 30 FPS
    DL_SCORE_THRESHOLD  = 0.65
    EWMA_ALPHA          = 0.30   # Smoothing factor

    def __init__(self, model_path: str, seq_len: int = 15, device: str = "cuda"):
        self.device     = torch.device(device)
        self.seq_len    = seq_len
        self.running    = False

        # Thread-safe queues
        self.frame_queue  = queue.Queue(maxsize=4)   # Frame capture → inference
        self.result_queue = queue.Queue(maxsize=4)   # Inference → GUI

        # Sliding buffers
        self.frame_buffer = deque(maxlen=seq_len)    # 15 frames for DL model
        self.ear_buffer   = deque(maxlen=5)          # Short-term EAR history
        self.perclos_calc = PERCLOSCalculator(window_seconds=60)  # 60-second PERCLOS

        # State variables
        self.consecutive_closed  = 0
        self.consecutive_yawning = 0
        self.ewma_score          = 0.0

        # Load and prepare model
        self.model = self._load_model(model_path)

        # MediaPipe runs on CPU — does not consume VRAM
        self.landmark_extractor = LandmarkExtractor()

        # Preprocessing transform (matches training val_transform)
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def _load_model(self, path: str):
        path_lower = path.lower()
        self.is_temporal = False
        self.is_yolo = False
        
        if "yolo" in path_lower:
            from ultralytics import YOLO
            self.is_yolo = True
            model = YOLO(path)
            # YOLO internally handles device mapping
            return model
            
        checkpoint = torch.load(path, map_location=self.device)
        
        if "mobilevit" in path_lower or "research" in path_lower:
            from src.models.mobilevit_gru import MobileViT_AttentionGRU
            model = MobileViT_AttentionGRU(num_classes=3, seq_len=self.seq_len)
            self.is_temporal = True
        elif "lstm" in path_lower:
            from src.models.cnn_lstm import CNN_LSTM
            model = CNN_LSTM(num_classes=3, seq_len=self.seq_len)
            self.is_temporal = True
        elif "mobilenet" in path_lower:
            from src.models.mobilenet_classifier import EyeStateClassifier
            model = EyeStateClassifier(num_classes=3)
        elif "efficientnet" in path_lower:
            from src.models.efficientnet_cls import build_efficientnet_b0
            model = build_efficientnet_b0(num_classes=3)
        else:
            # Fallback
            from src.models.mobilevit_gru import MobileViT_AttentionGRU
            model = MobileViT_AttentionGRU(num_classes=3, seq_len=self.seq_len)
            self.is_temporal = True

        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
            
        model.to(self.device)
        model.eval()
        return model

    def _producer_thread(self, camera_index: int = 0) -> None:
        """
        Thread A: Frame capture.
        Runs at 30 FPS, drops frames if inference can't keep up.
        I/O-bound operations release GIL — true parallelism achievable.
        """
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass  # Drop stale frame — freshness > completeness for safety

        cap.release()

    def _consumer_thread(self) -> None:
        """
        Thread B: Landmark extraction (CPU) + DL inference (GPU) + EWMA fusion.
        Concurrently: MediaPipe processes one frame while RTX 3050 handles the previous.
        """
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            h, w = frame.shape[:2]

            # ─ MediaPipe Landmark Extraction (CPU) ───────────────────────────
            landmarks = self.landmark_extractor.process(frame)
            if landmarks is None:
                continue  # No face detected in this frame

            # ─ Geometric Feature Computation (CPU) ───────────────────────────
            ear    = compute_avg_EAR(landmarks, LEFT_EYE_IDX, RIGHT_EYE_IDX)
            mar    = compute_MAR(landmarks, MOUTH_IDX)
            perclos = self.perclos_calc.update(ear)
            pitch, yaw, roll = compute_head_pose(landmarks, (h, w))

            # ─ Heuristic Alert Logic (instantaneous, no GPU) ─────────────────
            self.consecutive_closed  = self.consecutive_closed + 1 if ear < self.EAR_ALERT_THRESHOLD else 0
            self.consecutive_yawning = self.consecutive_yawning + 1 if mar > self.MAR_YAWN_THRESHOLD else 0

            heuristic_alert = (
                self.consecutive_closed  >= self.EAR_ALERT_FRAMES or
                self.consecutive_yawning >= self.MAR_YAWN_FRAMES  or
                perclos > 15.0 or
                abs(pitch) > 15.0  # Head nod
            )

            # ─ Deep Learning Inference (GPU) ─────────────────────────────────
            # The user trained explicitly on mouth/yawning crops (68x80 resolution focus).
            # Passing the full face ruins accuracy because the model expects a zoomed mouth!
            # We dynamically track the mouth landmarks and create a tight bounding box.
            mouth_pts = landmarks[MOUTH_IDX]
            x_min, y_min = np.min(mouth_pts, axis=0).astype(int)
            x_max, y_max = np.max(mouth_pts, axis=0).astype(int)
            
            # Add balanced padding to ensure the whole mouth region is captured
            cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
            size = max(x_max - x_min, y_max - y_min) + 40  # 40px padding for context
            
            x1, y1 = max(0, cx - size//2), max(0, cy - size//2)
            x2, y2 = min(w, cx + size//2), min(h, cy + size//2)
            
            mouth_crop = frame[y1:y2, x1:x2]
            
            # Fallback if crop is out of bounds
            if mouth_crop.size == 0:
                mouth_crop = frame
            else:
                # Resize specifically to match training dimensions before PIL transform
                mouth_crop = cv2.resize(mouth_crop, (80, 68))

            # Convert BGR to RGB for CNN
            frame_rgb = cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2RGB)
            
            if getattr(self, 'is_yolo', False):
                # YOLOv8 handles its own sequences/preprocessing
                results = self.model(frame_rgb, verbose=False)
                # YOLO probs object: assume drowsy is the last class
                if hasattr(results[0], 'probs') and results[0].probs is not None:
                    # Depending on how it's mapped, grab class 2 or max
                    probs = results[0].probs.data
                    dl_score = probs[-1].item()
                else:
                    dl_score = 0.0
            else:
                # PyTorch Standard Pipeline
                processed = self.preprocess(frame_rgb)
                self.frame_buffer.append(processed)

            dl_score = 0.0
            if not getattr(self, 'is_yolo', False) and len(self.frame_buffer) == self.seq_len:
                with torch.no_grad():
                    with autocast(device_type="cuda", dtype=torch.float16):
                        seq = torch.stack(list(self.frame_buffer)).unsqueeze(0).to(self.device)
                        
                        if getattr(self, 'is_temporal', True):  # Temporal models (LSTM/GRU)
                            logits = self.model(seq)
                        else:  # Static classifiers
                            seq_flat = seq.view(-1, 3, 224, 224)
                            logits_flat = self.model(seq_flat)
                            logits = logits_flat.mean(dim=0, keepdim=True)
                            
                        probs = torch.softmax(logits, dim=-1)
                        # Extract prob for class "2_drowsy"
                        dl_score = probs[0, -1].item() 

            # ─ EWMA Smoothing + Final Fusion ─────────────────────────────────
            self.ewma_score = (
                self.EWMA_ALPHA * dl_score +
                (1 - self.EWMA_ALPHA) * self.ewma_score
            )
            final_alert = self.ewma_score > self.DL_SCORE_THRESHOLD or heuristic_alert

            # Publish result to GUI queue
            try:
                self.result_queue.put_nowait({
                    "frame":    frame,
                    "ear":      round(ear, 3),
                    "mar":      round(mar, 3),
                    "perclos":  round(perclos, 1),
                    "pitch":    round(pitch, 1),
                    "dl_score": round(self.ewma_score, 3),
                    "alert":    final_alert
                })
            except queue.Full:
                pass

    def run(self, camera_index: int = 0) -> None:
        self.running = True
        threading.Thread(target=self._producer_thread, args=(camera_index,), daemon=True).start()
        threading.Thread(target=self._consumer_thread, daemon=True).start()

    def stop(self) -> None:
        self.running = False
