# src/training/trainer.py
import torch
from torch.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import torch.nn as nn

# ─── VRAM-optimized hyperparameters ──────────────────────────────────────────
MICRO_BATCH_SIZE  = 4    # Physical batch loaded onto GPU each step
ACCUMULATION_STEPS = 8   # Effective batch = 4 × 8 = 32 samples per optimizer step
SEQ_LEN           = 15   # Frames per temporal window
MAX_EPOCHS        = 50
LEARNING_RATE     = 1e-4
WEIGHT_DECAY      = 1e-4

def train_one_epoch(
    model: nn.Module,
    train_loader,
    optimizer: AdamW,
    scaler: GradScaler,
    criterion: nn.Module,
    device: torch.device,
    accum_steps: int = ACCUMULATION_STEPS
) -> float:
    """
    Single training epoch with all four VRAM optimization strategies active:
    1. Automatic Mixed Precision (AMP) — FP16 activations, halves VRAM
    2. Gradient Accumulation — simulates larger batch without more VRAM
    3. Gradient Clipping — prevents exploding gradients common in GRU training
    4. non_blocking transfers — overlaps CPU→GPU memory transfers with compute
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)  # set_to_none=True: faster than zero_()
    total_loss = 0.0
    n_batches  = len(train_loader)
    
    from tqdm import tqdm
    pbar = tqdm(enumerate(train_loader), total=n_batches, desc="Training")

    for i, (inputs, labels) in pbar:

        # ① Non-blocking transfer: CPU→GPU memory copy overlaps with previous iteration's compute
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # ② Automatic Mixed Precision: eligible ops (Conv2d, Linear) cast to FP16
        #    BatchNorm, softmax, and loss remain in FP32 for numerical stability
        with autocast(device_type="cuda", dtype=torch.float16):
            predictions = model(inputs)
            loss = criterion(predictions, labels)
            # ③ Normalize loss by accumulation steps before backward
            #    Without this, effective learning rate would scale with accum_steps
            loss = loss / accum_steps

        # ④ Scaled backward: GradScaler multiplies loss by a large factor (default ~65536)
        #    to prevent FP16 gradient underflow (gradients too small to represent in FP16)
        scaler.scale(loss).backward()

        # ⑤ Optimizer step only every accum_steps iterations (or at epoch end)
        is_last_batch = (i + 1 == n_batches)
        if (i + 1) % accum_steps == 0 or is_last_batch:
            # Unscale before clipping — clip operates on true gradient magnitudes
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Update weights and adjust the loss scaling factor
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accum_steps  # Unnormalize for logging

    return total_loss / n_batches


def build_training_components(model: nn.Module, class_weights: torch.Tensor):
    """Initialize optimizer, scheduler, criterion, and scaler."""
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),    # Standard Adam betas
        eps=1e-8
    )

    # Cosine Annealing with Warm Restarts
    # T_0=10: first cycle is 10 epochs; T_mult=2: each restart doubles the cycle length
    # This helps escape local minima by periodically resetting LR
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    # Weighted cross-entropy loss: compensates for class imbalance
    # (alert frames are 5-10× more common than drowsy frames in most datasets)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to("cuda"),
        label_smoothing=0.1     # Prevents overconfidence on noisy labels
    )

    scaler = GradScaler()       # Loss scaling for FP16 stability

    return optimizer, scheduler, criterion, scaler
