from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .model import DenseNet


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def load_model(cfg: dict) -> Tuple[DenseNet, torch.device]:
    device = _resolve_device(cfg["inference"]["device"])
    ckpt = torch.load(cfg["inference"]["checkpoint"], map_location=device, weights_only=False)
    saved_cfg = ckpt.get("cfg", cfg)
    model = DenseNet(saved_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, device


def _image_to_tensor(path: Union[str, Path], cfg: dict) -> torch.Tensor:
    data_cfg = cfg["data"]
    img = Image.open(path).convert("L")
    t = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((data_cfg["mean"],), (data_cfg["std"],)),
        transforms.Lambda(lambda x: x.view(-1)),
    ])
    return t(img).unsqueeze(0)


def predict(
    image_input: Union[str, Path, torch.Tensor],
    cfg: dict,
) -> Tuple[Union[int, torch.Tensor], torch.Tensor]:
    model, device = load_model(cfg)

    if isinstance(image_input, (str, Path)):
        x = _image_to_tensor(image_input, cfg).to(device)
    elif isinstance(image_input, torch.Tensor):
        x = image_input
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.to(device)
    else:
        raise TypeError(f"Expected path or Tensor, got {type(image_input)}")

    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)

    labels = probs.argmax(dim=1)
    if labels.shape[0] == 1:
        return int(labels.item()), probs.squeeze(0).cpu()
    return labels.cpu(), probs.cpu()
