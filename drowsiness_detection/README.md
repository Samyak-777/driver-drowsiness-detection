# Driver Drowsiness Detection System (MobileViT-AttentionGRU)

A research-grade, real-time driver drowsiness detection system following the **ANT (Antigravity Modular Architecture)** and **B.L.A.S.T.** protocol. Designed for high-performance inference on local hardware (RTX 3050).

## 🚀 Quick Start

### 1. Environment Setup
Create the environment using the provided YAML:
```bash
conda env create -f environment.yml
conda activate ddd
```

### 2. Data Preparation
Organize your processed frames into the following structure:
```
data/processed/
├── train/
│   ├── 0_alert/
│   ├── 1_low_vigilance/
│   └── 2_drowsy/
└── val/
    ├── ...
```
You can use `scripts/extract_frames.py` to extract frames from raw UTA-RLDD or similar video datasets.

### 3. Training
```bash
python -m src.training.main_train --config configs/base_config.yaml
```
Monitor results in real-time via TensorBoard:
```bash
tensorboard --logdir runs --port 6006
```

### 4. Running the Dashboard
```bash
python main.py --model models/mobilevit_gru_best.pt --camera 0
```

## 🏗️ Architecture Features
- **MobileViT-S Spatial Encoder:** Captures global self-attention across facial regions.
- **Attention-Augmented GRU:** Learns temporal dependencies over 15-frame sequences.
- **Hybrid Fusion:** Combines DL scores with geometric heuristics (EAR, MAR, PERCLOS, Head Pose).
- **VRAM Optimized:** Uses AMP (FP16) and Gradient Accumulation to stay within 4GB VRAM limits.
- **TensorRT Support:** Export to ONNX via `src.inference.onnx_exporter` for 100+ FPS deployment.

## 📖 Directory Structure
- `src/features/`: MediaPipe-based landmark extraction and geometric metric calculators.
- `src/models/`: Implementation of 8 model topologies for ablation studies.
- `src/training/`: Custom PyTorch trainer and multi-layer tracker (WandB/TensorBoard).
- `src/inference/`: Thread-safe real-time engine (Producer-Consumer).
- `app/`: PyQt5 Visual Dashboard.
- `configs/`: Centralized YAML configuration.

## ⚖️ License
MIT License.
