from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_dataloaders(cfg: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    data_cfg = cfg["data"]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((data_cfg["mean"],), (data_cfg["std"],)),
        transforms.Lambda(lambda x: x.view(-1)),
    ])

    full_train = datasets.MNIST(
        root=data_cfg["root"], train=True, download=True, transform=transform
    )
    test_set = datasets.MNIST(
        root=data_cfg["root"], train=False, download=True, transform=transform
    )

    n_val = int(len(full_train) * data_cfg["val_split"])
    n_train = len(full_train) - n_val
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_set, val_set = random_split(full_train, [n_train, n_val], generator=generator)

    batch = data_cfg["batch_size"]
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader
