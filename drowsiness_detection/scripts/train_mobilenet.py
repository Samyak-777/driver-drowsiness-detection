# drowsiness_detection/scripts/train_mobilenet.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import yaml

import sys
import os

# Add src to path if running as script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.dataset import DrowsinessDataset
from src.data.augmentations import get_train_transforms, get_val_transforms
from src.models.mobilenet_classifier import EyeStateClassifier
from src.training.trainer import train_one_epoch, build_training_components
from src.training.tracker import TrainingTracker

def main(config_path: str = "configs/base_config.yaml"):
    # 1. Load Config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    device = torch.device(config["hardware"]["device"])
    
    # 2. Setup Data
    train_transform = get_train_transforms(img_size=224)
    val_transform   = get_val_transforms(img_size=224)
    
    train_dataset = DrowsinessDataset("data/processed/train", train_transform)
    val_dataset   = DrowsinessDataset("data/processed/val",   val_transform)

    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=8, pin_memory=True)
    
    # 3. Build Model
    model = EyeStateClassifier(pretrained=True).to(device)
    
    # 4. Prepare Training Components
    # Assuming class weights for Alert (0) vs Drowsy (2)
    # Note: Dataset labels are 0, 1, 2. But we only have 0 and 2.
    # CrossEntropy handles this.
    class_weights = torch.tensor([1.0, 1.0, 4.0]).to(device) 
    optimizer, scheduler, criterion, scaler = build_training_components(model, class_weights)
    tracker = TrainingTracker("mobilenet_v3_static", config)
    
    # 5. Training Loop
    best_val_f1 = 0.0
    for epoch in range(1, 11): # Train for 10 epochs
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device)
        
        # Simple Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                outputs = model(X)
                _, predicted = outputs.max(1)
                total   += y.size(0)
                correct += predicted.eq(y).sum().item()
        
        val_acc = correct / total
        print(f"Epoch {epoch}: Val Acc = {val_acc:.4f}")
        
        tracker.log_epoch(epoch, train_loss, 0.0, val_acc, val_acc, scheduler.get_last_lr()[0])
        
        # Save checkpoints
        if val_acc > best_val_f1:
            best_val_f1 = val_acc
            torch.save(model.state_dict(), "models/mobilenet_best.pt")
            
        scheduler.step()

    tracker.close()

if __name__ == "__main__":
    main()
