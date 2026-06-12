# Blueprint

## Phases
1. **[X] Blueprint (Vision & Logic)**
   - Discovery, Data-First Schema approved.
2. **[X] Link (Connectivity)**
   - PyTorch CUDA fixed. Webcams and APIs verified.
3. **[X] Architect (The 3-Layer Build)**
   - Created `architecture/SOP_pipeline.md` (Layer 1).
   - Created deterministic Python logic in `tools/producer.py`, `tools/geometry.py`, `tools/engine.py`, `tools/main_controller.py` (Layer 3).
4. **[X] Stylize (Refinement & UI)**
   - Configured 5-variable OpenCV translucent panel overlay (EAR, MAR, Yawn, Drowsiness Score, Status).
   - Added threaded `winsound` audio beep for drop-in Windows capability without audio library locks.
   - Screen edges turn Red during Level 3 Alert condition.
5. **[ ] Trigger (Deployment)**
   - Execute test trigger.
   - Run system to confirm metrics against strict boundaries (3GB VRAM limit).

## Goals
Develop a hybrid, research-grade, real-time drowsiness detection system (CNN + geometric features + temporal smoothing) under the B.L.A.S.T. / A.N.T. framework. Features MUST include non-blocking threaded behavior, FP16 execution, and prevent camera crash blocking.

## Checklists
- [x] Phase 1-3 Completed.
- [x] Phase 4: Stylize the UI outputs and Alerts.
- [ ] Phase 5: Deployment Trigger.
