"""
utils.py
--------
Small helpers used by several scripts.
"""
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from models import build_model


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def evaluate_loader(model, loader, device):
    """Run the model over a loader. Returns loss, accuracy, macro-F1, predictions and true labels."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum, n = 0.0, 0
    preds, labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += criterion(out, y).item()
        n += y.numel()
        preds.append(out.argmax(dim=1).cpu())
        labels.append(y.cpu())
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    return {
        "loss": loss_sum / n,
        "acc": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "preds": preds,
        "labels": labels,
    }


def load_checkpoint(path, device):
    """Rebuild a model from a checkpoint saved by train.py."""
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
