from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


_ACTIVATIONS: dict[str, type] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
}


def _init_weights(module: nn.Linear, strategy: str) -> None:
    if strategy == "xavier":
        nn.init.xavier_uniform_(module.weight)
    elif strategy == "kaiming":
        nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
    # "default" leaves PyTorch's initialisation untouched


class DenseNet(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        model_cfg = cfg["model"]
        dims: List[int] = [784] + list(model_cfg["hidden_dims"]) + [10]
        act_cls = _ACTIVATIONS[model_cfg["activation"]]
        dropout_p: float = model_cfg["dropout"]
        use_bn: bool = model_cfg["batch_norm"]
        init_strategy: str = model_cfg["init"]

        layers: List[nn.Module] = []
        for i in range(len(dims) - 1):
            linear = nn.Linear(dims[i], dims[i + 1])
            _init_weights(linear, init_strategy)
            layers.append(linear)
            if i < len(dims) - 2:
                if use_bn:
                    layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(act_cls())
                if dropout_p > 0.0:
                    layers.append(nn.Dropout(dropout_p))

        self.net = nn.Sequential(*layers)
        n_params = sum(p.numel() for p in self.parameters())
        print(f"DenseNet | params: {n_params:,} | dims: {dims}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
