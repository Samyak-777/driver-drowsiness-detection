# Project Constitution

## Data Schemas
### Delivery Payload (Output Shape)
The core output logged at every prediction step (Level 2 - Logging) to a local `.csv` or `.json` file for research analysis.

**Input Stream:** USB Webcam frames (Producer Thread)

**Output Shape (JSON Representation):**
```json
{
  "timestamp": "ISO-8601 string",
  "features": {
    "EAR": "float (Eye Aspect Ratio)",
    "MAR": "float (Mouth Aspect Ratio)",
    "head_pose": {
      "pitch": "float (degrees)",
      "yaw": "float (degrees)",
      "roll": "float (degrees)"
    }
  },
  "predictions": {
    "yawn_prob": "float (MobileNet classification on mouth ROI)",
    "drowsy_score": "float (Temporally smoothed score)"
  },
  "drowsy_flag": "boolean (Triggered if EAR < threshold > 0.5s OR smoothed score is high)"
}
```

## Behavioral Rules
- **Rule 1 (Drowsiness Detection Logic):** 
  - `if EAR < threshold` for `> 0.5 sec` -> trigger drowsy.
  - `if yawning detected` -> increase score.
  - `if head tilt > threshold` -> increase score.
- **Rule 2 (False Positive Prevention):**
  - Ignore short blinks (`< 0.3 sec`).
  - Ignore talking (use CNN for yawn, not just geometric MAR).
  - Use temporal smoothing on the drowsiness score.
- **Rule 3 (System Stability):**
  - Camera Failure Handling: `if not ret: reconnect camera`.
- **Rule 4 (Performance Constraints on RTX 3050):**
  - VRAM: `<= 3GB usage`.
  - FPS: `>= 15 FPS`.
  - Model: Lightweight (MobileNet), FP16 preferred.
- **Rule 5 (Real-Time Behavior):**
  - No blocking operations. Use multithreading.
  - Inference must not slow down the camera feed.
- **DO NOT Rules:**
  - DO NOT use heavy models (ViT, ResNet50 full training).
  - DO NOT run inference on the full frame (use cropped ROIs).
  - DO NOT use a synchronous pipeline.
  - DO NOT ignore temporal consistency.

## Architectural Invariants
- 4-Layer "A.N.T." architecture:
  - Layer 1: Architecture (`architecture/`)
  - Layer 2: Navigation (Decision Making)
  - Layer 3: Tools (`tools/`)
  - `.tmp/` for intermediates
- "Data-First" Rule: Coding only begins once Payload shape is confirmed.
- Deterministic business logic.
- **Core System Components:**
  - Webcam input via OpenCV.
  - Local inference via PyTorch.
  - Local visualization via OpenCV window.
  - Multi-layer Output System (Level 1: UI, Level 2: Logging, Level 3: Alert).

## Maintenance Log (Finalized)
- **2026-04-04**: System successfully developed using B.L.A.S.T Protocol.
- PyTorch CUDA verified against standard Torchvision distributions for Ampere architectural compliance on the RTX 3050.
- All code explicitly segmented into `/tools/` via `.py` engines, and linked natively mapped through `main_controller.py`.
- No architectural deviations applied. The Hybrid Geometry + CNN engine is locked in Production State.
