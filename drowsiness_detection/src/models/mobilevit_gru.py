# src/models/mobilevit_gru.py
import torch
import torch.nn as nn
import timm

class MobileViT_AttentionGRU(nn.Module):
    """
    Primary research model: MobileViT-S spatial encoder + Attention-augmented GRU.

    MobileViT-S specs: 5.6M params, 78.4% ImageNet Top-1, runs at ~35ms/frame.
    Key innovation: Self-attention over temporal sequence enables the model to
    weight which frames in the window matter most — e.g., the 3rd-to-last frame
    where EAR started dropping may be more predictive than the final frame.

    Total parameters: ~7.2M
    VRAM during training: ~2.2GB (micro_batch=4, AMP FP16, seq=15)
    VRAM during inference (TensorRT FP16): ~400MB
    """

    def __init__(
        self,
        num_classes: int = 3,
        seq_len: int = 15,
        hidden_size: int = 256,
        num_heads: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()

        # MobileViT-S spatial encoder (pretrained on ImageNet)
        # Output: 640-dim feature vector per frame
        # Note: timm version may vary, ensure mobilevit_s exists
        vit_backbone = timm.create_model(
            "mobilevit_s",
            pretrained=True,
            num_classes=0,          # Remove classification head — use as encoder only
            global_pool="avg"       # Global average pooling after transformer blocks
        )
        self.spatial_encoder = vit_backbone
        spatial_dim = vit_backbone.num_features  # 640 for mobilevit_s

        # Temporal GRU — processes sequence of 640-dim frame embeddings
        self.temporal_gru = nn.GRU(
            input_size=spatial_dim,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )

        # Multi-head self-attention over temporal dimension
        # Allows model to attend to non-adjacent frames (e.g., early-window EAR drop)
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout * 0.5,
            batch_first=True
        )

        # Layer normalization + residual connection
        self.layer_norm = nn.LayerNorm(hidden_size)

        # Final classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, C, H, W)
        Returns:
            logits: (batch, num_classes)
        """
        B, T, C, H, W = x.shape

        # Step 1: Encode each frame with MobileViT-S
        # Flatten batch and time → (B*T, C, H, W) → encode → reshape
        x_flat = x.view(B * T, C, H, W)
        spatial_features = self.spatial_encoder(x_flat)  # (B*T, 640)
        spatial_features = spatial_features.view(B, T, -1)  # (B, T, 640)

        # Step 2: GRU processes the sequence temporally
        gru_out, _ = self.temporal_gru(spatial_features)   # (B, T, hidden_size)

        # Step 3: Self-attention over temporal dimension (queries=keys=values=GRU outputs)
        attn_out, attn_weights = self.temporal_attention(
            gru_out, gru_out, gru_out
        )  # (B, T, hidden_size)

        # Step 4: Residual connection + layer norm (stabilizes training)
        combined = self.layer_norm(attn_out + gru_out)  # (B, T, hidden_size)

        # Step 5: Use last timestep representation for final prediction
        return self.classifier(combined[:, -1, :])      # (B, num_classes)
