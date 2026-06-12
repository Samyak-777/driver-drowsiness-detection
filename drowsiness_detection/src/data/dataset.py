# src/data/dataset.py
import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import os
import glob
from typing import List, Callable, Optional, Tuple

class DrowsinessDataset(Dataset):
    """
    Static image dataset.
    Loads images for single-frame models (YOLOv8, MobileNet, EfficientNet).
    Folder structure expected:
    data_dir/
      0_alert/
      1_drowsy/
      2_yawn/
    """
    def __init__(self, data_dir: str, transform: Optional[Callable] = None):
        super().__init__()
        self.data_dir = data_dir
        self.transform = transform
        
        self.image_paths = []
        self.labels = []
        
        self.classes = sorted(os.listdir(data_dir))
        
        for cls_name in self.classes:
            cls_dir = os.path.join(data_dir, cls_name)
            if not os.path.isdir(cls_dir): continue
            
            # Extract label from prefix "0_alert" -> 0
            try:
                label = int(cls_name.split("_")[0])
            except (ValueError, IndexError):
                print(f"⚠ Warning: Could not parse label from {cls_name}. Skipping.")
                continue
                
            for ext in ('*.png', '*.jpg', '*.jpeg'):
                paths = glob.glob(os.path.join(cls_dir, ext))
                self.image_paths.extend(paths)
                self.labels.extend([label] * len(paths))


    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load BGR and convert to RGB
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            img = self.transform(img)
            
        return img, label

class SequenceDataset(Dataset):
    """
    Dataset for temporal models (CNN-GRU, MobileViT-AttentionGRU).
    Extracts sequences of length `seq_len` using a sliding window approach over video frames.
    """
    def __init__(self, sequences: List[List[str]], labels: List[int], seq_len: int = 15, transform: Optional[Callable] = None):
        """
        sequences: List of lists. Each inner list contains file paths for a single video sequence.
        labels: List of integer labels corresponding to each video sequence.
        """
        super().__init__()
        self.seq_len = seq_len
        self.transform = transform
        
        self.samples = []
        self.labels = []
        
        # Create sliding windows of size seq_len
        for seq_paths, label in zip(sequences, labels):
            if len(seq_paths) < seq_len:
                continue # Skip sequences shorter than seq_len
            for i in range(len(seq_paths) - seq_len + 1):
                self.samples.append(seq_paths[i : i + seq_len])
                self.labels.append(label)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        seq_paths = self.samples[idx]
        label = self.labels[idx]
        
        frames = []
        for img_path in seq_paths:
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if self.transform:
                img = self.transform(img)
            frames.append(img)
            
        # Stack into (seq_len, C, H, W)
        frames_tensor = torch.stack(frames)
        return frames_tensor, label
