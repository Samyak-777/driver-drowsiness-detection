# drowsiness_detection/scripts/organize_data.py
import os
import shutil
import random
from pathlib import Path

def organize_dataset(src_root, dest_root, split_ratio=0.8):
    """
    Organizes dataset/no_yawn and dataset/yawn into train/val folders.
    Mapping:
    - no_yawn -> 0_alert
    - yawn    -> 2_drowsy
    """
    src_root = Path(src_root)
    dest_root = Path(dest_root)
    
    mapping = {
        "no_yawn": "0_alert",
        "yawn":    "2_drowsy"
    }
    
    for src_folder, dest_label in mapping.items():
        src_path = src_root / src_folder
        if not src_path.exists():
            print(f"Skipping {src_path} (not found)")
            continue
            
        files = list(src_path.glob("*.jpg"))
        random.shuffle(files)
        
        split_idx = int(len(files) * split_ratio)
        train_files = files[:split_idx]
        val_files   = files[split_idx:]
        
        # Create directories
        (dest_root / "train" / dest_label).mkdir(parents=True, exist_ok=True)
        (dest_root / "val" / dest_label).mkdir(parents=True, exist_ok=True)
        
        print(f"Moving {len(train_files)} files to train/{dest_label}...")
        for f in train_files:
            shutil.copy(f, dest_root / "train" / dest_label / f.name)
            
        print(f"Moving {len(val_files)} files to val/{dest_label}...")
        for f in val_files:
            shutil.copy(f, dest_root / "val" / dest_label / f.name)

if __name__ == "__main__":
    # Assuming run from ITML root
    organize_dataset("dataset", "drowsiness_detection/data/processed")
    print("✓ Dataset organization complete.")
