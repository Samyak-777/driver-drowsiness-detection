# drowsiness_detection/scripts/extract_features.py
import cv2
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
import sys
import os

# Add src to path if running as script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.features.landmark_extractor import LandmarkExtractor, LEFT_EYE_IDX, RIGHT_EYE_IDX, MOUTH_IDX
from src.features.ear_calculator import compute_avg_EAR
from src.features.mar_calculator import compute_MAR
from src.features.head_pose import compute_head_pose

def extract_features(data_root, output_csv):
    """
    Scans data/processed/train and data/processed/val.
    Extracts geometric features for every image.
    Saves to CSV.
    """
    extractor = LandmarkExtractor()
    data_root = Path(data_root)
    results = []
    
    # Supported subfolders: train/0_alert, train/2_drowsy, val/0_alert, val/2_drowsy
    all_images = list(data_root.glob("**/*.jpg"))
    print(f"Extracting features from {len(all_images)} images...")
    
    for img_path in tqdm(all_images):
        frame = cv2.imread(str(img_path))
        if frame is None: continue
        
        h, w = frame.shape[:2]
        landmarks = extractor.process(frame)
        
        if landmarks is not None:
            ear = compute_avg_EAR(landmarks, LEFT_EYE_IDX, RIGHT_EYE_IDX)
            mar = compute_MAR(landmarks, MOUTH_IDX)
            pitch, yaw, roll = compute_head_pose(landmarks, (h, w))
            
            # Label from folder name (e.g. 0_alert -> 0)
            label = int(img_path.parent.name.split("_")[0])
            split = img_path.parent.parent.name # 'train' or 'val'
            
            results.append({
                "path": str(img_path.relative_to(data_root)),
                "split": split,
                "ear": ear,
                "mar": mar,
                "pitch": pitch,
                "yaw": yaw,
                "roll": roll,
                "label": label
            })
            
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"✓ Features saved to {output_csv}")

if __name__ == "__main__":
    extract_features("data/processed", "data/features_baseline.csv")

