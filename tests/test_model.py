import torch
import pytest
from src.model import DenseNet

_BASE_CFG = {
    "model": {
        "hidden_dims": [128, 64],
        "activation": "relu",
        "batch_norm": True,
        "dropout": 0.1,
        "init": "kaiming",
    }
}


def test_output_shape():
    model = DenseNet(_BASE_CFG)
    out = model(torch.randn(32, 784))
    assert out.shape == (32, 10)


@pytest.mark.parametrize("act", ["relu", "tanh", "leaky_relu"])
def test_activations(act):
    cfg = {"model": {**_BASE_CFG["model"], "activation": act}}
    model = DenseNet(cfg)
    assert model(torch.randn(4, 784)).shape == (4, 10)


def test_no_bn_no_dropout():
    cfg = {"model": {"hidden_dims": [64], "activation": "relu", "batch_norm": False, "dropout": 0.0, "init": "default"}}
    model = DenseNet(cfg)
    assert model(torch.randn(8, 784)).shape == (8, 10)


def test_serialisable(tmp_path):
    model = DenseNet(_BASE_CFG)
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    model2 = DenseNet(_BASE_CFG)
    model2.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    model2.eval()
    x = torch.randn(4, 784)
    assert torch.allclose(model(x), model2(x))
