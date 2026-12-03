"""
gradcam.py
----------
Grad-CAM written from scratch (no extra library), so you can explain every line.

Idea in one sentence: take the last convolutional feature maps, weight each map by how much
it pushed the model's score for the chosen class up, add them together, and show where the
result is large.

Example
  python gradcam.py --ckpt outputs/resnet18/best.pt --data_dir data/NEU --per_class 2
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data import DefectDataset, denormalize, find_samples, make_splits
from models import get_target_layer
from utils import get_device, load_checkpoint


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activations)

    def _save_activations(self, module, inputs, output):
        self.activations = output.detach()                  # the feature maps A_k
        output.register_hook(self._save_gradients)          # grab d(score)/dA_k on the way back

    def _save_gradients(self, grad):
        self.gradients = grad.detach()

    def __call__(self, x, class_idx=None):
        """x: (B, 3, H, W). Returns heatmaps (B, H, W) in [0, 1] and the model's logits."""
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1)
        score = logits.gather(1, class_idx.view(-1, 1)).sum()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # importance of each map
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        b = cam.shape[0]
        flat = cam.view(b, -1)
        mn = flat.min(dim=1)[0].view(b, 1, 1, 1)
        mx = flat.max(dim=1)[0].view(b, 1, 1, 1)
        cam = (cam - mn) / (mx - mn + 1e-8)
        return cam.squeeze(1).cpu(), logits.detach()


def overlay(image_chw: torch.Tensor, cam_hw: torch.Tensor, alpha: float = 0.45):
    """Blend a heatmap onto the original image (uses OpenCV for the colour map)."""
    img = (image_chw.permute(1, 2, 0).numpy() * 255).astype(np.uint8)          # RGB
    heat = cv2.applyColorMap((cam_hw.numpy() * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 1 - alpha, heat, alpha, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--per_class", type=int, default=2, help="test images shown per class")
    p.add_argument("--out", default=None, help="default: <ckpt folder>/gradcam.png")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = get_device(args.device)
    model, ckpt = load_checkpoint(args.ckpt, device)
    classes = ckpt["classes"]
    cam_engine = GradCAM(model, get_target_layer(model, ckpt["model_name"]))

    splits = make_splits(find_samples(args.data_dir), seed=ckpt["seed"])
    ds = DefectDataset(splits["test"], ckpt["img_size"], train=False)

    # first `per_class` test images of every class
    chosen = {c: [] for c in range(len(classes))}
    for i, (_, label) in enumerate(ds.samples):
        if len(chosen[label]) < args.per_class:
            chosen[label].append(i)

    n_rows, n_cols = len(classes), 2 * args.per_class
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols, 2.3 * n_rows))
    for row, cls_idx in enumerate(range(len(classes))):
        for k, i in enumerate(chosen[cls_idx]):
            x, y = ds[i]
            cam, logits = cam_engine(x.unsqueeze(0).to(device))
            pred = int(logits.argmax(dim=1))
            img = denormalize(x)
            ax_img, ax_cam = axes[row, 2 * k], axes[row, 2 * k + 1]
            ax_img.imshow(img.permute(1, 2, 0).numpy())
            ax_cam.imshow(overlay(img, cam[0]))
            colour = "green" if pred == y else "red"
            ax_img.set_title(f"true: {classes[y]}", fontsize=8)
            ax_cam.set_title(f"pred: {classes[pred]}", fontsize=8, color=colour)
            ax_img.axis("off")
            ax_cam.axis("off")
        for k in range(len(chosen[cls_idx]), args.per_class):     # class with too few test images
            axes[row, 2 * k].axis("off")
            axes[row, 2 * k + 1].axis("off")
    fig.suptitle(f"Grad-CAM - {ckpt['model_name']}  (red/orange = what the model looked at)", fontsize=11)
    fig.tight_layout()
    out = Path(args.out or Path(args.ckpt).parent / "gradcam.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
