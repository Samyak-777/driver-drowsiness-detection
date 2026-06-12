# src/utils/seeds.py
import torch
import numpy as np
import random
import os

def set_all_seeds(seed: int = 42) -> None:
    """
    Set all random seeds for complete reproducibility.
    Call this at the very top of every script, before any model or data initialization.
    """
    # Python built-in
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch CPU + GPU
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups

    # cuDNN determinism — trades slight speed for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False   # Must be False when deterministic=True

    # Ampere TF32 — enabled by default in PyTorch >= 1.11, speeds up matmul on RTX 30xx
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

set_all_seeds(42)
