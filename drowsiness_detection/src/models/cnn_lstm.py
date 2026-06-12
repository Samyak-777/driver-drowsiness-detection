# src/models/cnn_lstm.py
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class CNN_LSTM(nn.Module):
    """
    Hybrid spatial-temporal architecture.
    MobileNetV2 (spatial) → LSTM (temporal) → Classifier

    Memory: ~1.8GB VRAM at batch=8, seq_len=15. Use micro_batch=4 + accum=2.
    """

    def __init__(self, num_classes: int = 3, seq_len: int = 15,
                 hidden_size: int = 256, num_lstm_layers: int = 2):
        super().__init__()

        # Spatial encoder — pretrained MobileNetV2, features only (no classifier)
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
        self.spatial_encoder = nn.Sequential(
            backbone.features,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()                  # Output: (batch, 1280)
        )

        # Temporal modeler — 2-layer LSTM with dropout
        self.temporal_lstm = nn.LSTM(
            input_size=1280,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,             # Input shape: (batch, seq_len, features)
            dropout=0.3,
            bidirectional=False           # Unidirectional: cannot see future frames in real-time
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x shape: (batch, seq_len, C, H, W)"""
        B, T, C, H, W = x.shape

        # Encode all frames independently (vectorized over batch × time)
        x_flat = x.view(B * T, C, H, W)
        features = self.spatial_encoder(x_flat)   # (B*T, 1280)
        features = features.view(B, T, -1)        # (B, T, 1280)

        # Process temporal sequence through LSTM
        lstm_out, _ = self.temporal_lstm(features) # (B, T, hidden)

        # Use only the last timestep's hidden state for classification
        return self.classifier(lstm_out[:, -1, :])  # (B, num_classes)
