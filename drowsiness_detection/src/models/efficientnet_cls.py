# src/models/efficientnet_cls.py
import timm
import torch.nn as nn

def build_efficientnet_b0(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """
    EfficientNet-B0 for single-frame drowsiness classification.
    5.3M params — fits in 900MB VRAM at batch=16.
    """
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=0.3,          # Dropout before final layer
        drop_path_rate=0.2      # Stochastic depth for regularization
    )
    return model
