"""
corruptions.py
--------------
Simulated "bad factory conditions" applied to an image tensor.

Every function works on a tensor x of shape (3, H, W) with values in [0, 1]
(i.e. BEFORE ImageNet normalisation).

Four corruption types, five severity levels each (1 = mild, 5 = harsh):

    brightness : image gets darker      (under-exposed camera / dim lamp)
    contrast   : image gets flatter     (hazy lens, dust, glare)
    blur       : image gets out of focus (vibration, wrong focus distance)
    noise      : random grain           (cheap sensor, low light)

Severity 0 means "no corruption".
"""
import math
import random

import torch
import torchvision.transforms.functional as TF

CORRUPTIONS = ["brightness", "contrast", "blur", "noise"]
SEVERITIES = [1, 2, 3, 4, 5]

# One value per severity level (index 0 = severity 1 ... index 4 = severity 5)
BRIGHTNESS_FACTOR = [0.80, 0.60, 0.45, 0.30, 0.20]  # pixel value multiplied by this
CONTRAST_FACTOR = [0.80, 0.60, 0.40, 0.30, 0.20]    # distance from mean multiplied by this
BLUR_SIGMA = [0.5, 1.0, 1.5, 2.0, 3.0]              # gaussian blur strength (pixels)
NOISE_STD = [0.02, 0.05, 0.08, 0.12, 0.18]          # gaussian noise strength


def apply_corruption(x: torch.Tensor, name, severity: int) -> torch.Tensor:
    """Apply one corruption at one severity. severity 0 or name None = unchanged."""
    if name is None or severity == 0:
        return x
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be 0..5, got {severity}")
    i = severity - 1

    if name == "brightness":
        out = x * BRIGHTNESS_FACTOR[i]
    elif name == "contrast":
        mean = x.mean(dim=(1, 2), keepdim=True)
        out = (x - mean) * CONTRAST_FACTOR[i] + mean
    elif name == "blur":
        sigma = BLUR_SIGMA[i]
        k = 2 * math.ceil(3 * sigma) + 1  # kernel size must be odd
        out = TF.gaussian_blur(x, kernel_size=[k, k], sigma=[sigma, sigma])
    elif name == "noise":
        out = x + torch.randn_like(x) * NOISE_STD[i]
    else:
        raise ValueError(f"unknown corruption '{name}', choose from {CORRUPTIONS}")

    return out.clamp(0.0, 1.0)


class AddGaussianNoise:
    """Training-time augmentation: add random noise with a random strength."""

    def __init__(self, max_std: float = 0.18, p: float = 0.5):
        self.max_std = max_std
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            std = random.uniform(0.0, self.max_std)
            x = (x + torch.randn_like(x) * std).clamp(0.0, 1.0)
        return x
