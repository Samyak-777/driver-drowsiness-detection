# Research, Discoveries, Constraints

- Scanned `implementation.md` detailing the Driver Drowsiness Detection System.
- Constrained to ASUS VivoBook 15 Pro hardware with RTX 3050 Laptop GPU (4 GB VRAM) and Ryzen 7 5800HS CPU (16 threads).
- Pipeline runs a Producer-Consumer Multithreading pattern.
- Incorporates multiple deep learning models, ranging from KNN baselines to MobileViT Attention-GRU architectures. 
- Must translate this hybrid Python/C++ logic into deterministic execution scripts under the `tools/` and `architecture/` B.L.A.S.T. layout.
