# drowsiness_detection/scripts/train_research.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import yaml

import sys
import os

# Add src to path if running as script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.dataset import SequenceDataset
from src.data.augmentations import get_train_transforms, get_val_transforms
from src.models.mobilevit_gru import MobileViT_AttentionGRU
from src.training.trainer import train_one_epoch, build_training_components
from src.training.tracker import TrainingTracker

def main(config_path: str = "configs/base_config.yaml"):
    # 1. Load Config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    device = torch.device(config["hardware"]["device"])
    seq_len = config.get("seq_len", 15)
    
    # 2. Setup Data
    train_transform = get_train_transforms(img_size=224)
    val_transform   = get_val_transforms(img_size=224)
    
    # Assuming frames are in data/processed/train/0_alert and 2_drowsy
    # We group them into windows of indices (e.g., 0-14, 1-15, etc.)
    # In practice: Scan folders and build sequence indices
    def get_sequences(root):
        sequences = []
        labels = []
        for label_folder in Path(root).iterdir():
            if not label_folder.is_dir(): continue
            label = int(label_folder.name.split("_")[0])
            files = sorted(list(label_folder.glob("*.jpg")))
            
            # Simple windowing (stride=seq_len)
            for i in range(0, len(files) - seq_len, seq_len):
                seq_paths = [str(f) for f in files[i : i + seq_len]]
                sequences.append(seq_paths)
                labels.append(label)
        return sequences, labels

    train_seqs, train_labels = get_sequences("data/processed/train")
    val_seqs, val_labels     = get_sequences("data/processed/val")

    
    train_dataset = SequenceDataset(train_seqs, train_labels, seq_len, train_transform)
    val_dataset   = SequenceDataset(val_seqs,   val_labels,   seq_len, val_transform)
    
    # Batch size reduced for research model complexity on 4GB VRAM
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=4)
    
    # 3. Build Model
    model = MobileViT_AttentionGRU(num_classes=3, seq_len=seq_len).to(device)
    
    # 4. Optimizer, Scheduler, Tracker
    class_weights = torch.tensor([1.0, 1.0, 5.0]).to(device) # High weight for Drowsy (2)
    optimizer, scheduler, criterion, scaler = build_training_components(model, class_weights)
    tracker = TrainingTracker("mobilevit_gru_research_final", config)
    
    # 5. Training Loop
    print(f"Starting research training on {len(train_seqs)} sequences...")
    for epoch in range(1, 21): # Train for 20 epochs
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device)
        
        # Validation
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
        
        # Early Stopping check
        tracker.check_early_stopping(0.0, model, "models/research_best.pt")

        
        scheduler.step()

    tracker.close()

if __name__ == "__main__":
    main()
