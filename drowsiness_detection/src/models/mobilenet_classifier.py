# src/models/mobilenet_classifier.py
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

class EyeStateClassifier(nn.Module):
    """
    Binary classifier: eyes-open (0) vs. eyes-closed (1).
    Input: 64×64 eye ROI crops.
    Uses depthwise separable convolutions → 3.4M params, fits in 600MB VRAM.
    """

    def __init__(self, pretrained: bool = True, freeze_backbone_epochs: int = 5):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = mobilenet_v2(weights=weights)

        # Replace classification head with 3-class output (Alert, Vigilant, Drowsy)
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1280, 256),
            nn.GELU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 3) # 3 outputs
        )

        self.model = backbone
        self.freeze_backbone_epochs = freeze_backbone_epochs

    def freeze_backbone(self):
        """Call for first N epochs: only train the classification head."""
        for param in self.model.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Call after N epochs: fine-tune the entire network."""
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class YawnClassifier(nn.Module):
    """
    Binary classifier: no-yawn (0) vs. yawn (1).
    Input: 128×128 mouth ROI crops.
    MobileNetV3-Small (2.5M params) — smallest effective backbone for this task.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        in_features = backbone.classifier[3].in_features
        backbone.classifier[3] = nn.Linear(in_features, 2)
        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
