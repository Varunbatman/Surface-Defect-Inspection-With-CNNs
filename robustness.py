"""
robustness.py
-------------
The "does it survive bad factory conditions?" test.

For every model it measures test accuracy and macro-F1 on:
    clean images (severity 0)
    4 corruptions (brightness, contrast, blur, noise) x 5 severities each

Example (compare the three models)
  python robustness.py --data_dir data/NEU \
      --ckpts cnn=outputs/cnn/best.pt resnet18=outputs/resnet18/best.pt \
              resnet18_robust=outputs/resnet18_robust/best.pt

Outputs (in --out_dir): results.csv, robustness_curves.png, robustness_table.md
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from corruptions import CORRUPTIONS, SEVERITIES
from data import find_samples, get_test_loader, make_splits
from utils import evaluate_loader, get_device, load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpts", nargs="+", required=True, help="name=path/to/best.pt  (one or more)")
    p.add_argument("--out_dir", default="outputs/robustness")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = get_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = find_samples(args.data_dir)
    rows = []   # (model, corruption, severity, acc, macro_f1)

    for item in args.ckpts:
        name, path = item.split("=", 1)
        model, ckpt = load_checkpoint(path, device)
        splits = make_splits(samples, seed=ckpt["seed"])
        img_size = ckpt["img_size"]
        print(f"\n=== {name} ({ckpt['model_name']}, robust_training={ckpt.get('robust', False)}) ===")

        # clean images, once
        torch.manual_seed(0)
        clean = evaluate_loader(model, get_test_loader(splits, img_size, args.batch_size), device)
        print(f"  clean                 acc={clean['acc']:.4f}  macro-F1={clean['macro_f1']:.4f}")
        for corruption in CORRUPTIONS:
            rows.append((name, corruption, 0, clean["acc"], clean["macro_f1"]))
            for sev in SEVERITIES:
                torch.manual_seed(0)   # same noise pattern for every model -> fair comparison
                loader = get_test_loader(splits, img_size, args.batch_size, corruption, sev)
                r = evaluate_loader(model, loader, device)
                rows.append((name, corruption, sev, r["acc"], r["macro_f1"]))
                print(f"  {corruption:<10} sev {sev}     acc={r['acc']:.4f}  macro-F1={r['macro_f1']:.4f}")

    # ---- CSV ----
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "corruption", "severity", "accuracy", "macro_f1"])
        w.writerows(rows)

    # ---- curves: one panel per corruption, one line per model ----
    names = [item.split("=", 1)[0] for item in args.ckpts]
    fig, axes = plt.subplots(1, len(CORRUPTIONS), figsize=(4 * len(CORRUPTIONS), 3.6), sharey=True)
    for ax, corruption in zip(axes, CORRUPTIONS):
        for name in names:
            pts = sorted((r[2], r[3]) for r in rows if r[0] == name and r[1] == corruption)
            ax.plot([s for s, _ in pts], [a for _, a in pts], marker="o", label=name)
        ax.set_title(corruption)
        ax.set_xlabel("severity (0 = clean)")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "robustness_curves.png", dpi=150)
    plt.close(fig)

    # ---- markdown table: clean accuracy, and accuracy at the harshest level (severity 5) ----
    lookup = {(r[0], r[1], r[2]): r[3] for r in rows}
    lines = ["| Model | Clean acc | " + " | ".join(f"{c} @5" for c in CORRUPTIONS) + " |",
             "|---|---|" + "---|" * len(CORRUPTIONS)]
    for name in names:
        clean_acc = lookup[(name, CORRUPTIONS[0], 0)]
        cells = [f"{lookup[(name, c, 5)]:.3f}" for c in CORRUPTIONS]
        lines.append(f"| {name} | {clean_acc:.3f} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (out_dir / "robustness_table.md").write_text(table + "\n")
    print("\n" + table)
    print(f"\nSaved results.csv, robustness_curves.png, robustness_table.md to {out_dir}/")


if __name__ == "__main__":
    main()
