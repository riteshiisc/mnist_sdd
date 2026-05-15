from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .data import get_dataloaders
from .model import DenseNet


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _build_optimizer(model: nn.Module, t_cfg: dict) -> torch.optim.Optimizer:
    lr = t_cfg["lr"]
    name = t_cfg["optimizer"]
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {name!r}")


def _build_scheduler(optimizer: torch.optim.Optimizer, t_cfg: dict):
    name = t_cfg["scheduler"]
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_cfg["epochs"])
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=t_cfg.get("step_size", 5),
            gamma=t_cfg.get("step_gamma", 0.5),
        )
    return None


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    train_mode: bool,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    model.train(train_mode)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train_mode):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train_mode and optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return total_loss / total, correct / total


def train_for_tuning(cfg: dict) -> float:
    """Short training run that returns final val_acc. Used by the tuning pipeline."""
    torch.manual_seed(cfg["seed"])
    device = _resolve_device(cfg["training"]["device"])
    train_loader, val_loader, _ = get_dataloaders(cfg)
    model = DenseNet(cfg).to(device)
    optimizer = _build_optimizer(model, cfg["training"])
    scheduler = _build_scheduler(optimizer, cfg["training"])
    criterion = nn.CrossEntropyLoss()

    for _ in range(cfg["training"]["epochs"]):
        _run_epoch(model, train_loader, criterion, device, True, optimizer)
        if scheduler:
            scheduler.step()

    _, val_acc = _run_epoch(model, val_loader, criterion, device, False)
    return val_acc


def train(cfg: dict) -> DenseNet:
    torch.manual_seed(cfg["seed"])
    device = _resolve_device(cfg["training"]["device"])
    t_cfg = cfg["training"]

    train_loader, val_loader, _ = get_dataloaders(cfg)
    model = DenseNet(cfg).to(device)
    optimizer = _build_optimizer(model, t_cfg)
    scheduler = _build_scheduler(optimizer, t_cfg)
    criterion = nn.CrossEntropyLoss()

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    start_epoch = 1
    if t_cfg.get("resume", False) and (ckpt_dir / "last.pt").exists():
        ckpt = torch.load(ckpt_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if scheduler is not None and ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
            # T_max was saved from the previous run's epoch count; re-apply from
            # the current config so the cosine period covers the full run.
            if hasattr(scheduler, "T_max"):
                scheduler.T_max = t_cfg["epochs"]
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {ckpt['epoch']}")

    best_val_acc = 0.0
    patience_counter = 0
    patience = t_cfg.get("early_stop_patience", 0)

    csv_path = results_dir / "metrics.csv"
    file_mode = "a" if t_cfg.get("resume", False) else "w"
    with open(csv_path, file_mode, newline="") as f:
        writer = csv.writer(f)
        if file_mode == "w":
            writer.writerow(["epoch", "train_loss", "val_loss", "val_acc"])

        for epoch in range(start_epoch, t_cfg["epochs"] + 1):
            train_loss, _ = _run_epoch(model, train_loader, criterion, device, True, optimizer)
            val_loss, val_acc = _run_epoch(model, val_loader, criterion, device, False)

            if scheduler:
                scheduler.step()

            writer.writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}", f"{val_acc:.4f}"])
            f.flush()
            print(
                f"Epoch {epoch:3d} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.4%}"
            )

            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                    "cfg": cfg,
                },
                ckpt_dir / "last.pt",
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(
                    {"epoch": epoch, "model_state": model.state_dict(), "cfg": cfg},
                    ckpt_dir / "best.pt",
                )
            else:
                patience_counter += 1
                if patience > 0 and patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch} ({patience} epochs without improvement)")
                    break

    print(f"Training complete. Best val_acc: {best_val_acc:.4%}")
    return model
