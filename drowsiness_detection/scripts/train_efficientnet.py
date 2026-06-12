# drowsiness_detection/scripts/train_efficientnet.py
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
from src.models.efficientnet_cls import build_efficientnet_b0
from src.training.trainer import train_one_epoch, build_training_components
from src.training.tracker import TrainingTracker

def main(config_path: str = "configs/base_config.yaml"):
    # 1. Load Config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    device = torch.device(config["hardware"]["device"])
    
    # 2. Setup Data (Resizing 68x80 to 224x224)
    train_transform = get_train_transforms(img_size=224)
    val_transform   = get_val_transforms(img_size=224)
    
    train_dataset = DrowsinessDataset("data/processed/train", train_transform)
    val_dataset   = DrowsinessDataset("data/processed/val",   val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=8, pin_memory=True)
    
    # 3. Build Model (Model 4 in Model Zoo)
    model = build_efficientnet_b0(num_classes=3, pretrained=True).to(device)
    
    # 4. Prepare Training Components
    class_weights = torch.tensor([1.0, 1.0, 5.0]).to(device) 
    optimizer, scheduler, criterion, scaler = build_training_components(model, class_weights)
    tracker = TrainingTracker("efficientnet_b0_static", config)
    
    # 5. Training Loop
    print(f"Starting EfficientNet-B0 training...")
    for epoch in range(1, 11): # 10 Epochs for comparison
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
        tracker.check_early_stopping(0.0, model, "models/efficientnet_best.pt")
        
        scheduler.step()

    tracker.close()

if __name__ == "__main__":
    main()
