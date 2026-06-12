# src/data/augmentations.py
import torch
from torchvision.transforms import v2

def get_train_transforms(img_size: int = 128):
    """
    Data augmentations for training.
    Simulates rough in-car environment conditions:
    various lighting, slight blurring (vibrations), and partial occlusions (sunglasses).
    """
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((img_size, img_size), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        v2.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0), # Sunglasses simulation
        v2.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),                      # Vibration simulation
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_val_transforms(img_size: int = 128):
    """
    Transforms for validation/inference.
    Only resizes and normalizes, no random augmentations.
    """
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((img_size, img_size), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
