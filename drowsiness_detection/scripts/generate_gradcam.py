# drowsiness_detection/scripts/generate_gradcam.py
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.mobilenet_classifier import EyeStateClassifier

def generate_heatmap(image_path: str, model_path: str, output_path: str, target_class: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model
    model = EyeStateClassifier()
    checkpoint = torch.load(model_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    
    # Target the last convolutional layer of MobileNetV2 features
    target_layers = [model.model.features[-1]]
    
    # 2. Load and Preprocess Image
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"Failed to load {image_path}")
        return
        
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))
    
    # Normalize image to [0, 1] for visualization
    rgb_img_float = np.float32(img_resized) / 255
    
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    input_tensor = preprocess(img_resized).unsqueeze(0)
    
    # 3. Generate Grad-CAM
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(target_class)]
    
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]
    
    # Superimpose heatmap
    visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)
    
    # 4. Save Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img_resized)
    axes[0].set_title("Original Image Crop")
    axes[0].axis('off')
    
    axes[1].imshow(visualization)
    axes[1].set_title(f"Grad-CAM (Class {target_class})")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"✓ Saved Grad-CAM visualization to {output_path}")

if __name__ == "__main__":
    import os
    os.makedirs("results/xai", exist_ok=True)
    
    # Test on a drowsy image (class 2)
    # Assumes images exist in processed data
    sample_img = "data/processed/train/2_drowsy"
    try:
        sample_img = os.path.join(sample_img, os.listdir(sample_img)[0])
        generate_heatmap(
            image_path=sample_img,
            model_path="models/mobilenet_best.pt",
            output_path="results/xai/gradcam_drowsy.png",
            target_class=2
        )
    except Exception as e:
        print(f"Error finding sample image: {e}")
