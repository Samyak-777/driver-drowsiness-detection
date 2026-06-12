# src/models/cnn_gru.py
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

class CNN_GRU(nn.Module):
    """
    MobileNetV3-Small + 2-layer GRU.
    Most memory-efficient temporal model: ~1.2GB VRAM at batch=16, seq=15 with AMP.
    Recommended for users who need real-time + temporal context with minimal VRAM overhead.
    """

    def __init__(self, num_classes: int = 3, seq_len: int = 15, hidden_size: int = 256):
        super().__init__()

        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.spatial_encoder = nn.Sequential(
            backbone.features,
            backbone.avgpool,
            nn.Flatten()             # MobileNetV3-Small output: (batch, 576)
        )

        self.temporal_gru = nn.GRU(
            input_size=576,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.25
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        features = self.spatial_encoder(x.view(B * T, C, H, W)).view(B, T, -1)
        gru_out, _ = self.temporal_gru(features)
        return self.classifier(gru_out[:, -1, :])
