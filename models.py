"""
models.py
---------
Two models to compare:

  cnn       : a small CNN written from scratch (4 conv blocks)  -> the BASELINE
  resnet18  : ResNet-18 pretrained on ImageNet, last layer swapped for 6 classes
              -> the MAIN MODEL (transfer learning)
"""
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 6


class SmallCNN(nn.Module):
    """
    4 blocks of  Conv -> BatchNorm -> ReLU -> MaxPool,  then average-pool and a linear layer.
    Each block halves the image size and doubles the number of feature maps.
    """

    def __init__(self, num_classes=NUM_CLASSES, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        blocks, in_ch = [], 3
        for w in widths:
            blocks.append(nn.Sequential(
                nn.Conv2d(in_ch, w, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(w),
                nn.ReLU(inplace=False),
                nn.MaxPool2d(2),
            ))
            in_ch = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    if name == "cnn":
        return SmallCNN(num_classes)
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unknown model '{name}'. Choose 'cnn' or 'resnet18'.")


def get_target_layer(model: nn.Module, name: str) -> nn.Module:
    """The layer Grad-CAM looks at: the last convolutional feature maps."""
    if name == "cnn":
        return model.features[-1][2]      # ReLU output of the last block (before pooling)
    if name == "resnet18":
        return model.layer4[-1]
    raise ValueError(name)
