import torch
from src.data import get_dataloaders

_CFG = {
    "seed": 42,
    "data": {
        "root": "./data",
        "val_split": 0.1,
        "batch_size": 32,
        "mean": 0.1307,
        "std": 0.3081,
    },
}


def test_batch_shapes():
    train_loader, val_loader, test_loader = get_dataloaders(_CFG)
    x, y = next(iter(train_loader))
    assert x.shape == (32, 784), f"Expected (32, 784), got {x.shape}"
    assert x.dtype == torch.float32
    assert y.shape == (32,)
    assert y.dtype == torch.int64


def test_split_sizes():
    train_loader, val_loader, test_loader = get_dataloaders(_CFG)
    n_train = sum(len(y) for _, y in train_loader)
    n_val = sum(len(y) for _, y in val_loader)
    n_test = sum(len(y) for _, y in test_loader)
    assert n_train + n_val == 60_000
    assert n_test == 10_000


def test_reproducible_split():
    # Shuffle produces different batch orders; verify the underlying split indices match.
    train1, val1, _ = get_dataloaders(_CFG)
    train2, val2, _ = get_dataloaders(_CFG)
    assert list(train1.dataset.indices) == list(train2.dataset.indices)
    assert list(val1.dataset.indices) == list(val2.dataset.indices)
