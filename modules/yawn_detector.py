import torch
import torch.nn as nn
from torchvision import models

class YawnDetector:
    def __init__(self, model_path="models/yawn_model.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load MobileNetV2 architecture identical to training
        self.model = models.mobilenet_v2(pretrained=False)
        self.model.classifier[1] = nn.Linear(self.model.last_channel, 2)
        
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        except FileNotFoundError:
            print(f"[WARNING] Model weights not found at {model_path}. Proceeding with untrained model.")
            
        self.model = self.model.to(self.device)
        self.model.eval()

    def predict(self, image_tensor):
        """
        Runs the yawning detection model.
        Assumes image_tensor is already transformed to (B, C, H, W) and normalized.
        """
        if image_tensor is None:
            return 0 # Default to no yawn
            
        image_tensor = image_tensor.to(self.device).half() # Phase 10 optimization fallback support
        with torch.no_grad():
            from torch.amp import autocast
            with autocast('cuda'): # Phase 10: Enable FP16
                output = self.model(image_tensor)
                _, pred = torch.max(output, 1)
        return pred.item()
