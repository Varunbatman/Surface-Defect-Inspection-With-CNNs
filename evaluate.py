"""
evaluate.py
-----------
Detailed test-set evaluation of one trained checkpoint:
accuracy, macro-F1, per-class precision / recall / F1, and a confusion matrix picture.

Example
  python evaluate.py --ckpt outputs/resnet18/best.pt --data_dir data/NEU
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from data import find_samples, get_test_loader, make_splits
from utils import evaluate_loader, get_device, load_checkpoint


def plot_confusion(cm, classes, path, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--out_dir", default=None, help="default: the checkpoint's folder")
    args = p.parse_args()

    device = get_device(args.device)
    model, ckpt = load_checkpoint(args.ckpt, device)
    classes = ckpt["classes"]
    out_dir = Path(args.out_dir or Path(args.ckpt).parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = make_splits(find_samples(args.data_dir), seed=ckpt["seed"])
    loader = get_test_loader(splits, ckpt["img_size"], args.batch_size)
    res = evaluate_loader(model, loader, device)

    report_txt = classification_report(res["labels"], res["preds"], target_names=classes, digits=4)
    report_dict = classification_report(res["labels"], res["preds"], target_names=classes,
                                        output_dict=True)
    cm = confusion_matrix(res["labels"], res["preds"], labels=list(range(len(classes))))

    print(f"model={ckpt['model_name']}  test images={len(res['labels'])}")
    print(f"accuracy={res['acc']:.4f}  macro-F1={res['macro_f1']:.4f}\n")
    print(report_txt)

    metrics = {
        "model": ckpt["model_name"],
        "robust_training": ckpt.get("robust", False),
        "test_acc": res["acc"],
        "test_macro_f1": res["macro_f1"],
        "per_class_f1": {c: report_dict[c]["f1-score"] for c in classes},
        "confusion_matrix": cm.tolist(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "classification_report.txt").write_text(report_txt)
    plot_confusion(cm, classes, out_dir / "confusion_matrix.png",
                   f"{ckpt['model_name']} - test set")
    print(f"\nSaved metrics.json, classification_report.txt, confusion_matrix.png to {out_dir}/")


if __name__ == "__main__":
    main()
