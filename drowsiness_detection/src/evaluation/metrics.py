# src/evaluation/metrics.py
import torch
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time

CLASS_NAMES = ["Alert", "Low Vigilance", "Drowsy"]

def full_evaluation(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    output_dir: str = "results"
) -> dict:
    """
    Comprehensive evaluation suite. Produces:
    - Classification report (per-class P/R/F1)
    - Confusion matrix heatmap
    - ROC-AUC curves (one-vs-rest)
    - Latency and throughput benchmarks
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    latencies = []

    with torch.no_grad():
        for X, y in data_loader:
            X = X.to(device)

            t0 = time.perf_counter()
            logits = model(X)
            # Ensure GPU finishes before recording time
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            latencies.append((t1 - t0) * 1000)  # ms

            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())
            all_probs.extend(probs)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    # ─ Classification Report ─────────────────────────────────────────────────
    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES)
    with open(Path(output_dir) / "classification_report.txt", "w") as f:
        f.write(report)
    print(report)

    # ─ Confusion Matrix ───────────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={"label": "Count"})
    plt.title(f"Confusion Matrix — {model.__class__.__name__}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confusion_matrix.png", dpi=150)
    plt.close()

    # ─ ROC-AUC ───────────────────────────────────────────────────────────────
    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = 0.0

    # ─ Latency Stats ─────────────────────────────────────────────────────────
    p50_lat = np.percentile(latencies, 50)
    p95_lat = np.percentile(latencies, 95)
    fps     = 1000.0 / np.mean(latencies) if latencies else 0.0

    return {
        "macro_f1":   f1_score(all_labels, all_preds, average="macro"),
        "roc_auc":    auc,
        "p50_lat_ms": p50_lat,
        "p95_lat_ms": p95_lat,
        "fps":        fps
    }
