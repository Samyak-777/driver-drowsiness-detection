# src/training/main_train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import yaml
import argparse

from src.utils.seeds import set_all_seeds
from src.data.dataset import DrowsinessDataset, SequenceDataset
from src.data.augmentations import get_train_transforms, get_val_transforms
from src.models.mobilevit_gru import MobileViT_AttentionGRU
from src.training.trainer import train_one_epoch, build_training_components
from src.training.tracker import TrainingTracker

def main(config_path: str):
    # 1. Load Config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    set_all_seeds(config["global_seed"])
    device = torch.device(config["hardware"]["device"])
    
    # 2. Setup Data
    # Note: Logic to split data into train/val loaders
    # For now, assuming directories are populated
    train_transform = get_train_transforms(img_size=224)
    val_transform   = get_val_transforms(img_size=224)
    
    # Placeholder for actual split logic
    # In practice: load all paths and split, then create Dataset objects
    # For this template:
    train_dir = Path(config["paths"]["data_processed"]) / "train"
    val_dir   = Path(config["paths"]["data_processed"]) / "val"
    
    # Dummy weights for CrossEntropy (compensate for imbalance)
    # Alert usually >> Drowsy/Yawn
    class_weights = torch.tensor([1.0, 5.0, 5.0]).to(device) 
    
    # Sequence context
    seq_len = config.get("seq_len", 15)
    
    # Using SequenceDataset for the primary research model
    # Note: Requires list of sequences. For now we use the static placeholder
    # In production: train_dataset = SequenceDataset(train_sequences, train_labels, seq_len, train_transform)
    
    # 3. Build Model
    model = MobileViT_AttentionGRU(num_classes=3, seq_len=seq_len).to(device)
    
    # 4. Optimizer & Tracker
    optimizer, scheduler, criterion, scaler = build_training_components(model, class_weights)
    tracker = TrainingTracker("mobilevit_gru_run1", config)
    
    # 5. Training Loop
    epochs = config["hardware"].get("epochs", 50)
    for epoch in range(1, epochs + 1):
        # trainer.train_one_epoch handles mixed precision and gradient accumulation
        # Use dummy loader or real loader
        # train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device)
        
        # val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)
        
        # tracker.log_epoch(epoch, train_loss, val_loss, val_acc, val_f1, scheduler.get_last_lr()[0])
        
        # stop = tracker.check_early_stopping(val_loss, model, f"models/mobilevit_gru_best.pt")
        # if stop: break
        
        # scheduler.step()
        pass

    tracker.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    args = parser.parse_args()
    main(args.config)
