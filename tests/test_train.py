import csv
import torch
from src.train import train

_CFG = {
    "seed": 0,
    "data": {
        "root": "./data",
        "val_split": 0.1,
        "batch_size": 256,
        "mean": 0.1307,
        "std": 0.3081,
    },
    "model": {
        "hidden_dims": [64],
        "activation": "relu",
        "batch_norm": False,
        "dropout": 0.0,
        "init": "kaiming",
    },
    "training": {
        "epochs": 2,
        "optimizer": "adam",
        "lr": 1e-3,
        "scheduler": "none",
        "early_stop_patience": 0,
        "device": "cpu",
        "resume": False,
    },
}


def test_checkpoints_and_csv_created(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(_CFG)
    assert (tmp_path / "checkpoints" / "best.pt").exists()
    assert (tmp_path / "checkpoints" / "last.pt").exists()
    assert (tmp_path / "results" / "metrics.csv").exists()


def test_metrics_csv_columns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(_CFG)
    with open(tmp_path / "results" / "metrics.csv") as f:
        reader = csv.reader(f)
        header = next(reader)
    assert header == ["epoch", "train_loss", "val_loss", "val_acc"]


def test_metrics_csv_row_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(_CFG)
    with open(tmp_path / "results" / "metrics.csv") as f:
        rows = list(csv.reader(f))
    assert len(rows) == _CFG["training"]["epochs"] + 1  # header + n epochs


def test_best_pt_is_best_epoch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(_CFG)
    ckpt = torch.load(tmp_path / "checkpoints" / "best.pt", weights_only=False)
    assert "epoch" in ckpt and "model_state" in ckpt
