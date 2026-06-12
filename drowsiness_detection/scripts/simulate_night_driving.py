# drowsiness_detection/scripts/simulate_night_driving.py
import torch
import cv2
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from pathlib import Path
import sys
import os
from tqdm import tqdm

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data.dataset import DrowsinessDataset
from src.models.mobilenet_classifier import EyeStateClassifier

class NightDrivingTransform:
    """
    Applies severe brightness reduction and ISO noise to simulate night cams.
    """
    def __init__(self, brightness_scale=0.3, noise_std=25.0):
        self.brightness_scale = brightness_scale
        self.noise_std = noise_std
        
    def __call__(self, img_pil):
        # 1. To Numpy
        img = np.array(img_pil, dtype=np.float32)
        
        # 2. Darken (Low Light)
        img = img * self.brightness_scale
        
        # 3. Add Gaussian Noise (Cheap Sensor ISO)
        noise = np.random.normal(0, self.noise_std, img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        
        # 4. Back to PIL
        from PIL import Image
        return Image.fromarray(img)

def run_stress_test(model_path: str, output_csv: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model (MobileNet as an example proxy)
    model = EyeStateClassifier()
    checkpoint = torch.load(model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    # 2. Prepare Degraded Data
    val_transform = transforms.Compose([
        NightDrivingTransform(brightness_scale=0.25, noise_std=30.0),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_dataset = DrowsinessDataset("data/processed/val", transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=16, pin_memory=True)

    # 3. Benchmark
    print(f"Testing Night Vision Robustness on {model_path}...")
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in tqdm(val_loader):
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            _, predicted = outputs.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
            
    acc = correct / total
    print(f"Night Vision Accuracy: {acc*100:.2f}% (Daytime Baseline: ~98.2%)")

    # 4. Save
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame([{"model": model_path, "night_accuracy": acc}])
    df.to_csv(output_csv, index=False)

if __name__ == "__main__":
    run_stress_test("models/mobilenet_best.pt", "results/stress_test_scores.csv")
