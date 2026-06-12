# drowsiness_detection/scripts/train_yolov8_cls.py
from ultralytics import YOLO
import os

def main():
    # 1. Load Pretrained YOLOv8-Classification model
    model = YOLO('yolov8n-cls.pt') 

    # 2. Train on our processed data
    # Ultralytics expects data in a specific folder format:
    # data/processed/train/
    #   0_alert/*.jpg
    #   2_drowsy/*.jpg
    results = model.train(
        data='data/processed', 
        epochs=10, 
        imgsz=224, 
        batch=16,
        device='0', # Use GPU
        project='runs/yolov8_cls',
        name='drowsy_classifier'
    )
    
    # 3. Save best weights
    success = model.export(format='onnx')
    print(f"✓ YOLOv8 Model trained and exported: {success}")

if __name__ == "__main__":
    main()
