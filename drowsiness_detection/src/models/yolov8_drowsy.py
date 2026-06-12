# src/models/yolov8_drowsy.py
from ultralytics import YOLO

def train_yolov8_drowsy(config_path: str = "configs/yolov8_config.yaml") -> YOLO:
    """
    Fine-tune YOLOv8n on drowsiness detection dataset.
    Pretrained on COCO — transfers well to face detection.
    Training time on RTX 3050: ~45 min for 50 epochs.
    """
    model = YOLO("yolov8n.pt")  # Download pretrained COCO weights

    results = model.train(
        data=config_path,       # YAML with train/val paths + class names: [alert, drowsy]
        epochs=50,
        imgsz=640,
        batch=16,               # Fits comfortably in 4GB VRAM
        device="cuda:0",
        workers=8,              # Use Ryzen 7's 16 threads
        amp=True,               # Automatic mixed precision
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        close_mosaic=10,        # Disable mosaic augmentation last 10 epochs
        project="runs/yolov8",
        name="drowsy_detector",
        save=True,
        plots=True,             # Saves training curves, confusion matrix
        verbose=True
    )
    return model
