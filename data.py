"""
data.py
-------
Everything about getting images into the model:

  1. find_samples()  - scan a folder, work out each image's class from its name
  2. make_splits()   - stratified train / val / test split (same seed = same split)
  3. DefectDataset   - loads one image, applies augmentation / corruption, normalises
  4. get_loaders()   - gives you ready-to-use DataLoaders

Run `python data.py --data_dir data/NEU` first to check that your folder is read correctly.
You should see 6 classes with 300 images each (1800 in total).
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from corruptions import AddGaussianNoise, apply_corruption

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
# Some copies of the dataset use short file names such as Cr_1.bmp, In_1.bmp, ...
SHORT_CODES = {"cr": 0, "in": 1, "pa": 2, "ps": 3, "rs": 4, "sc": 5}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------------
# 1. Finding the images and their labels
# ----------------------------------------------------------------------------
def _match_label(text: str):
    t = text.lower().replace(" ", "_")
    for idx, cls in enumerate(CLASSES):
        if t.startswith(cls):
            return idx
    if t in SHORT_CODES:                       # folder named "Cr", "In", ...
        return SHORT_CODES[t]
    m = re.match(r"([a-z]{2})[_\-]?\d+", t)    # file named "Cr_1", "PS_12", ...
    if m and m.group(1) in SHORT_CODES:
        return SHORT_CODES[m.group(1)]
    return None


def infer_label(path: Path):
    """Try the file name first, then the folder name."""
    label = _match_label(path.stem)
    if label is None:
        label = _match_label(path.parent.name)
    return label


def find_samples(data_dir):
    """Return a sorted list of (image_path, class_index)."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data folder not found: {root}")
    samples = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            label = infer_label(p)
            if label is not None:
                samples.append((p, label))
    if not samples:
        raise RuntimeError(f"No labelled images found under {root}. Check the folder / file names.")
    return samples


# ----------------------------------------------------------------------------
# 2. Splitting
# ----------------------------------------------------------------------------
def make_splits(samples, seed=42, val_frac=0.15, test_frac=0.15):
    """Stratified split: every class keeps the same proportion in train / val / test."""
    labels = [s[1] for s in samples]
    train_val, test = train_test_split(
        samples, test_size=test_frac, stratify=labels, random_state=seed
    )
    tv_labels = [s[1] for s in train_val]
    val_size = val_frac / (1.0 - test_frac)
    train, val = train_test_split(
        train_val, test_size=val_size, stratify=tv_labels, random_state=seed
    )
    return {"train": train, "val": val, "test": test}


# ----------------------------------------------------------------------------
# 3. Dataset
# ----------------------------------------------------------------------------
class DefectDataset(Dataset):
    """
    train=True  -> random flips / rotation (and, if robust=True, lighting / blur / noise)
    train=False -> no randomness; optionally apply ONE fixed corruption for testing
    """

    def __init__(self, samples, img_size=224, train=False, robust=False,
                 corruption=None, severity=0):
        self.samples = samples
        self.corruption = corruption
        self.severity = severity

        ops = [T.Grayscale(num_output_channels=3), T.Resize((img_size, img_size))]
        if train:
            ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15)]
            if robust:
                # ranges chosen to cover the test corruptions (see corruptions.py)
                ops += [
                    T.ColorJitter(brightness=(0.2, 1.5), contrast=(0.2, 1.5)),
                    T.RandomApply([T.GaussianBlur(kernel_size=19, sigma=(0.1, 3.0))], p=0.5),
                ]
        ops.append(T.ToTensor())                       # -> float tensor in [0, 1]
        if train and robust:
            ops.append(AddGaussianNoise(max_std=0.18, p=0.5))
        self.pre = T.Compose(ops)
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("L")
        x = self.pre(img)
        x = apply_corruption(x, self.corruption, self.severity)   # no-op if None / 0
        return self.norm(x), label


# ----------------------------------------------------------------------------
# 4. Loaders
# ----------------------------------------------------------------------------
def get_loaders(data_dir, batch_size=32, img_size=224, robust=False, seed=42, num_workers=2):
    samples = find_samples(data_dir)
    splits = make_splits(samples, seed=seed)
    train_ds = DefectDataset(splits["train"], img_size, train=True, robust=robust)
    val_ds = DefectDataset(splits["val"], img_size, train=False)
    test_ds = DefectDataset(splits["test"], img_size, train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, splits


def get_test_loader(splits, img_size=224, batch_size=32, corruption=None, severity=0):
    """Test loader with one fixed corruption (used by robustness.py). num_workers=0 so noise is reproducible."""
    ds = DefectDataset(splits["test"], img_size, train=False,
                       corruption=corruption, severity=severity)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalisation so a tensor can be shown as a picture."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x.cpu() * std + mean).clamp(0, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check that the dataset folder is read correctly")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    samples = find_samples(args.data_dir)
    print(f"Found {len(samples)} labelled images")
    counts = Counter(label for _, label in samples)
    for idx, cls in enumerate(CLASSES):
        print(f"  {cls:<18} {counts.get(idx, 0)}")
    if len(samples) != 1800:
        print("\nWARNING: NEU-DET should have 1800 images (300 per class).")
        if len(samples) > 1800:
            print("The folder may hold two copies of the dataset - point --data_dir at only one.")
        else:
            print("Some images are missing - check that the download / unzip finished.")
    splits = make_splits(samples, seed=args.seed)
    print({k: len(v) for k, v in splits.items()})
