import os
import torch
import pytest
from src.train import train
from src.infer import predict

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
        "epochs": 1,
        "optimizer": "adam",
        "lr": 1e-3,
        "scheduler": "none",
        "early_stop_patience": 0,
        "device": "cpu",
        "resume": False,
    },
    "inference": {
        "checkpoint": "checkpoints/best.pt",
        "device": "cpu",
    },
}


@pytest.fixture(scope="module")
def trained_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("trained")
    original = os.getcwd()
    os.chdir(d)
    train(_CFG)
    os.chdir(original)
    return d


def test_single_predict(trained_dir, monkeypatch):
    monkeypatch.chdir(trained_dir)
    label, probs = predict(torch.randn(784), _CFG)
    assert isinstance(label, int)
    assert 0 <= label <= 9
    assert probs.shape == (10,)
    assert abs(probs.sum().item() - 1.0) < 1e-5


def test_batch_predict(trained_dir, monkeypatch):
    monkeypatch.chdir(trained_dir)
    labels, probs = predict(torch.randn(5, 784), _CFG)
    assert labels.shape == (5,)
    assert probs.shape == (5, 10)
    assert torch.allclose(probs.sum(dim=1), torch.ones(5), atol=1e-5)
