"""Generate a single PNG combining training/validation/test curves and
per-class classification visualizations for the MNIST DenseNet project.

This is a standalone read-only utility: it does not modify any existing code.
It reads:
  - results/metrics.csv      (train/val curves logged during training)
  - checkpoints/best.pt      (trained model for test-set evaluation)
  - config.yaml              (data + model + inference config)

Output:
  - results/report.png
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from matplotlib.gridspec import GridSpec

from src.data import get_dataloaders
from src.infer import load_model


ROOT = Path(__file__).parent
CFG_PATH = ROOT / "config.yaml"
METRICS_CSV = ROOT / "results" / "metrics.csv"
OUT_PNG = ROOT / "results" / "report.png"


def load_metrics(path: Path):
    epochs, tr_loss, val_loss, val_acc = [], [], [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            tr_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            val_acc.append(float(row["val_acc"]))
    return (
        np.array(epochs),
        np.array(tr_loss),
        np.array(val_loss),
        np.array(val_acc),
    )


def evaluate_test(cfg: dict):
    _, _, test_loader = get_dataloaders(cfg)
    model, device = load_model(cfg)

    all_preds, all_labels, all_losses = [], [], []
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item()
            n += y.size(0)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy())
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    test_loss = total_loss / n
    test_acc = float((preds == labels).mean())
    return preds, labels, test_loss, test_acc


def confusion_matrix(labels, preds, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    return cm


def per_class_metrics(cm: np.ndarray):
    # Per-class precision, recall, F1, accuracy (recall = per-class accuracy)
    n = cm.shape[0]
    precision = np.zeros(n)
    recall = np.zeros(n)
    f1 = np.zeros(n)
    for i in range(n):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        precision[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall[i] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1[i] = (
            2 * precision[i] * recall[i] / (precision[i] + recall[i])
            if (precision[i] + recall[i]) > 0
            else 0.0
        )
    return precision, recall, f1


def main():
    with open(CFG_PATH) as f:
        cfg = yaml.safe_load(f)

    epochs, tr_loss, val_loss, val_acc = load_metrics(METRICS_CSV)
    preds, labels, test_loss, test_acc = evaluate_test(cfg)
    cm = confusion_matrix(labels, preds, 10)
    precision, recall, f1 = per_class_metrics(cm)

    fig = plt.figure(figsize=(16, 11), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig)

    # 1. Loss curves
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, tr_loss, "-o", label="Train loss", color="#1f77b4", markersize=4)
    ax1.plot(epochs, val_loss, "-s", label="Val loss", color="#ff7f0e", markersize=4)
    ax1.axhline(test_loss, color="#2ca02c", linestyle="--",
                label=f"Test loss = {test_loss:.4f}")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training / Validation / Test Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    # 2. Accuracy curve
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, val_acc * 100, "-s", label="Val accuracy",
             color="#ff7f0e", markersize=4)
    ax2.axhline(test_acc * 100, color="#2ca02c", linestyle="--",
                label=f"Test acc = {test_acc * 100:.2f}%")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Validation / Test Accuracy")
    ax2.grid(alpha=0.3)
    ax2.legend()

    # 3. Per-class precision/recall/F1
    ax3 = fig.add_subplot(gs[0, 2])
    x = np.arange(10)
    w = 0.27
    ax3.bar(x - w, precision, w, label="Precision", color="#1f77b4")
    ax3.bar(x,     recall,    w, label="Recall",    color="#ff7f0e")
    ax3.bar(x + w, f1,        w, label="F1",        color="#2ca02c")
    ax3.set_xticks(x)
    ax3.set_xlabel("Class")
    ax3.set_ylabel("Score")
    ax3.set_ylim(0.9, 1.005)
    ax3.set_title("Per-Class Precision / Recall / F1 (Test)")
    ax3.legend(loc="lower right")
    ax3.grid(axis="y", alpha=0.3)

    # 4. Confusion matrix (raw counts)
    ax4 = fig.add_subplot(gs[1, 0:2])
    im = ax4.imshow(cm, cmap="Blues")
    ax4.set_xticks(range(10))
    ax4.set_yticks(range(10))
    ax4.set_xlabel("Predicted")
    ax4.set_ylabel("True")
    ax4.set_title(f"Confusion Matrix (Test, acc = {test_acc * 100:.2f}%)")
    thresh = cm.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax4.text(j, i, int(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=8)
    fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

    # 5. Per-class test accuracy
    ax5 = fig.add_subplot(gs[1, 2])
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    bars = ax5.barh(np.arange(10), per_class_acc * 100, color="#4c72b0")
    ax5.set_yticks(np.arange(10))
    ax5.set_xlabel("Accuracy (%)")
    ax5.set_ylabel("Class")
    ax5.set_xlim(95, 100)
    ax5.invert_yaxis()
    ax5.set_title("Per-Class Test Accuracy")
    ax5.grid(axis="x", alpha=0.3)
    for bar, v in zip(bars, per_class_acc):
        ax5.text(v * 100 + 0.05, bar.get_y() + bar.get_height() / 2,
                 f"{v * 100:.2f}", va="center", fontsize=8)

    fig.suptitle("MNIST DenseNet — Training, Validation & Test Report",
                 fontsize=15, fontweight="bold")
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"Saved: {OUT_PNG}")
    print(f"Test loss = {test_loss:.4f} | Test accuracy = {test_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
