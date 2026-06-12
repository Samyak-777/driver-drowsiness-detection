# src/training/tracker.py
import torch
from torch.utils.tensorboard import SummaryWriter
from rich.console import Console
from rich.table import Table
import wandb
import time
from typing import Optional

class TrainingTracker:
    """
    Three-layer training tracker:
    Layer 1: TensorBoard — offline, always available, no account needed
    Layer 2: Weights & Biases — cloud sync, rich visualization, free tier
    Layer 3: Rich console — beautiful terminal output with live VRAM gauge
    """

    def __init__(self, model_name: str, config: dict, log_dir: str = "runs"):
        self.model_name = model_name
        self.log_dir    = f"{log_dir}/{model_name}"
        self.console    = Console()
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.start_time = time.time()
        self.current_epoch = 0
        self.last_f1 = 0.0

        # TensorBoard: no account needed, runs locally
        self.writer = SummaryWriter(log_dir=self.log_dir)

        # Weights & Biases: cloud tracking (comment out if no account)
        try:
            # Set mode to "disabled" if no credentials found to prevent blocking
            import os
            if not os.getenv("WANDB_API_KEY"):
                os.environ["WANDB_MODE"] = "disabled"
                self.console.print("[yellow]⚠ No WANDB_API_KEY found. Running in offline/disabled mode.[/]")
            
            wandb.init(
                project="driver-drowsiness-detection",
                name=model_name,
                config={
                    **config,
                    "gpu": "RTX 3050 Laptop 4GB",
                    "cuda": torch.version.cuda
                }
            )
        except Exception as e:
            self.console.print(f"[yellow]⚠ WandB initialization failed ({e}). Skipping cloud logging.[/]")


    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_acc: float,
        val_f1: float,
        lr: float
    ) -> None:
        """Log all metrics for the completed epoch."""
        self.current_epoch = epoch
        self.last_f1 = val_f1

        # VRAM statistics
        vram_allocated = torch.cuda.memory_allocated() / 1e9
        vram_peak      = torch.cuda.max_memory_allocated() / 1e9
        elapsed_min    = (time.time() - self.start_time) / 60

        # ─ TensorBoard ───────────────────────────────────────────────────────
        self.writer.add_scalar("Loss/train",        train_loss,     epoch)
        self.writer.add_scalar("Loss/val",           val_loss,       epoch)
        self.writer.add_scalar("Metrics/val_acc",    val_acc,        epoch)
        self.writer.add_scalar("Metrics/val_f1",     val_f1,        epoch)
        self.writer.add_scalar("Optimizer/lr",       lr,             epoch)
        self.writer.add_scalar("VRAM/allocated_GB",  vram_allocated, epoch)
        self.writer.add_scalar("VRAM/peak_GB",       vram_peak,      epoch)
        self.writer.flush()

        # ─ Weights & Biases ──────────────────────────────────────────────────
        if wandb.run:
            wandb.log({
                "train_loss": train_loss, "val_loss": val_loss,
                "val_acc": val_acc, "val_f1": val_f1,
                "learning_rate": lr,
                "vram_allocated_gb": vram_allocated,
                "vram_peak_gb": vram_peak,
                "elapsed_minutes": elapsed_min
            }, step=epoch)

        # ─ Rich Console ──────────────────────────────────────────────────────
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_row(
            f"[cyan]Epoch {epoch:03d}[/]",
            f"Train: [red]{train_loss:.4f}[/]",
            f"Val: [green]{val_loss:.4f}[/]",
            f"Acc: [yellow]{val_acc * 100:.1f}%[/]",
            f"F1: [magenta]{val_f1:.3f}[/]",
            f"LR: [blue]{lr:.2e}[/]",
            f"VRAM: [bold cyan]{vram_allocated:.2f}/{4.0:.1f}GB[/]"
        )
        self.console.print(table)

    def check_early_stopping(
        self,
        val_loss: float,
        model: torch.nn.Module,
        checkpoint_path: str,
        patience: int = 10
    ) -> bool:
        """
        Saves best model checkpoint and returns True if training should stop.
        """
        if val_loss < self.best_val_loss:
            self.best_val_loss   = val_loss
            self.patience_counter = 0
            torch.save({
                "epoch": self.current_epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_f1": self.last_f1
            }, checkpoint_path)
            self.console.print(f"[bold green]✓ New best model saved → {checkpoint_path}[/]")
            if wandb.run:
                wandb.run.summary["best_val_loss"] = val_loss
        else:
            self.patience_counter += 1
            self.console.print(
                f"[yellow]⚠ No improvement. Patience: {self.patience_counter}/{patience}[/]"
            )

        return self.patience_counter >= patience

    def close(self):
        self.writer.close()
        if wandb.run:
            wandb.finish()
