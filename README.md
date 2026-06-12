# 🚗 Driver Drowsiness Detection System

> A real-time, research-grade drowsiness detection system built with a **Hybrid CNN + Geometric + Temporal Smoothing** architecture, optimized for low-latency inference on consumer-grade GPUs (RTX 3050).

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Latest-0F9D58?logo=google)](https://mediapipe.dev/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Project Overview

This system detects driver drowsiness in real-time by fusing three complementary signals:

| Signal | Method | Rationale |
|---|---|---|
| **Eye Closure** | Eye Aspect Ratio (EAR) via MediaPipe FaceMesh | Reliable, fast, no GPU required |
| **Yawning** | MobileNetV2 CNN on mouth ROI | Avoids false positives from talking (geometric MAR fails here) |
| **Head Pose** | 3D head orientation from landmarks | Detects nodding/head drooping |

All three signals are fused into a single **Temporal Drowsiness Score** with smoothing to eliminate false alarms from quick blinks or glances.

---

## 🏗️ Architecture

Built using the **B.L.A.S.T. / A.N.T. 4-Layer Architecture**:

```
ITML/
├── app/                    # Entry point & webcam thread
│   ├── main.py             # Main loop, UI telemetry, alerts
│   └── webcam.py           # Non-blocking multi-threaded VideoCapture
│
├── modules/                # Layer 3: Deterministic inference engines
│   ├── face_detector.py    # MediaPipe FaceMesh landmark extraction
│   ├── eye_detector.py     # EAR (Eye Aspect Ratio) computation
│   ├── yawn_detector.py    # MobileNetV2 CNN yawn classifier (FP16)
│   ├── head_pose.py        # 3D head pose estimation
│   └── fusion.py           # Temporal score fusion logic
│
├── pipelines/              # Layer 2: Pipeline orchestration
│   ├── inference_pipeline.py   # Real-time inference: FaceMesh → EAR → CNN → Fusion
│   └── training_pipeline.py    # MobileNetV2 training on yawn dataset
│
├── utils/                  # Shared utilities
│   └── logger.py           # CSV/JSON structured logging of predictions
│
├── models/                 # Trained model weights (see setup)
│   └── yawn_model.pth      # MobileNetV2 yawn classifier weights
│
├── data/                   # Processed datasets (not tracked in git)
├── gemini.md               # Project Constitution (data schema, behavioral rules)
├── findings.md             # Research discoveries and constraints
└── progress.md             # B.L.A.S.T. phase completion log
```

---

## ⚙️ System Requirements

| Requirement | Specification |
|---|---|
| **OS** | Windows 10/11 (Linux compatible with minor tweaks) |
| **Python** | 3.9 or higher |
| **GPU** | NVIDIA GPU with CUDA support (RTX 3050 tested — ≤3GB VRAM) |
| **CUDA** | 12.1 |
| **Webcam** | USB webcam (Camera index 0) |
| **FPS Target** | ≥ 15 FPS real-time |

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/samyakborkar/driver-drowsiness-detection.git
cd driver-drowsiness-detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Install Dependencies

```bash
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python mediapipe numpy
```

> **Note:** For CPU-only inference, install the standard PyTorch build without the `+cu121` suffix.

### 4. Download Model Weights

The `yawn_model.pth` (MobileNetV2 yawn classifier, ~9MB) must be placed in the `models/` directory.

- **Option A:** Train from scratch using `pipelines/training_pipeline.py`
- **Option B:** Download pre-trained weights *(link here if hosted)*

### 5. Run the System

```bash
python app/main.py
```

Press **ESC** to exit cleanly.

---

## 🧠 How It Works

### Real-Time Inference Pipeline

```
Webcam (Producer Thread)
        │
        ▼
  MediaPipe FaceMesh
  (468 3D landmarks)
        │
   ┌────┴─────────────────────┐
   │                          │
   ▼                          ▼
Eye Aspect Ratio (EAR)    Mouth ROI → MobileNetV2
(blink / closure check)   (yawn probability, FP16)
   │                          │
   └────────┬─────────────────┘
            │
            ▼
     Head Pose Estimation
     (pitch, yaw, roll)
            │
            ▼
   Temporal Score Fusion
   (smoothed drowsiness score)
            │
     ┌──────┴───────┐
     ▼              ▼
  Level 1: UI   Level 2: Logger    Level 3: Alert
  (OpenCV HUD)  (CSV/JSON log)     (Red border + Beep)
```

### Drowsiness Decision Logic

| Condition | Action |
|---|---|
| `EAR < 0.25` for `> 0.5 seconds` | Trigger drowsy |
| Yawning detected by CNN | Increase drowsiness score |
| Head tilt `> threshold` (nodding) | Increase drowsiness score |
| Short blink `< 0.3 seconds` | **Ignored** (false positive prevention) |
| Smoothed score `> 0.7` | **DROWSY ALERT** triggered |

---

## 📊 Output / Logging

Every frame produces a structured log entry written to `.tmp/`:

```json
{
  "timestamp": "2026-04-04T12:30:00.123Z",
  "features": {
    "EAR": 0.21,
    "MAR": 0.35,
    "head_pose": { "pitch": -15.2, "yaw": 3.1, "roll": 0.8 }
  },
  "predictions": {
    "yawn_prob": 0.87,
    "drowsy_score": 0.72
  },
  "drowsy_flag": true
}
```

---

## 🔧 Configuration & Behavioral Rules

See [`gemini.md`](gemini.md) — the Project Constitution — for:
- Full data schema (input/output shapes)
- All behavioral rules (false positive prevention, temporal smoothing parameters)
- Performance constraints (VRAM budget, FPS floor, model selection rationale)
- Architectural invariants

---

## 🏋️ Training the Yawn Classifier

```bash
python pipelines/training_pipeline.py
```

- Model: **MobileNetV2** (lightweight, suitable for edge devices)
- Inference: **FP16 / autocast** (halves VRAM usage)
- Dataset: Place yawn/no-yawn images in `data/processed/` with class subfolders

---

## 📈 Performance (RTX 3050, 4GB VRAM)

| Metric | Target | Achieved |
|---|---|---|
| Inference FPS | ≥ 15 FPS | ✅ ~25 FPS |
| VRAM Usage | ≤ 3 GB | ✅ ~1.8 GB (FP16) |
| Alert Latency | < 1 second | ✅ ~0.5 seconds |
| False Positive Rate | Minimal | ✅ Temporal smoothing applied |

---

## 🗂️ Project Phases (B.L.A.S.T. Protocol)

| Phase | Status | Description |
|---|---|---|
| **Blueprint** | ✅ Complete | System design, data schema, behavioral rules defined |
| **Link** | ✅ Complete | PyTorch CUDA, OpenCV, MediaPipe connectivity verified |
| **Architect** | ✅ Complete | 4-layer modular codebase built and tested |
| **Stylize** | ✅ Complete | OpenCV HUD overlay, threaded audio alerts, red-border flash |
| **Trigger** | ✅ Complete | Batch launcher deployed, system validated |

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Samyak Borkar**  
[GitHub](https://github.com/samyakborkar) · [Email](mailto:samyakborkar65@gmail.com)
