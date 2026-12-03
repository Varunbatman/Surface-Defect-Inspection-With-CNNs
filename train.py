"""
train.py
--------
Train one model and save the best checkpoint (chosen by validation macro-F1).

Examples
  python train.py --model cnn      --data_dir data/NEU --epochs 30
  python train.py --model resnet18 --data_dir data/NEU --epochs 15
  python train.py --model resnet18 --data_dir data/NEU --epochs 15 --robust      # with corruption-aware augmentation
  python train.py --model resnet18 --data_dir data/NEU --epochs 15 --no_pretrained  # ablation: no transfer learning

The test set is NOT used during training. It is evaluated once, at the end.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import CLASSES, get_loaders
from models import build_model
from utils import count_params, evaluate_loader, get_device, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default: 1e-3 for cnn, 3e-4 for resnet18")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--robust", action="store_true", help="add lighting / blur / noise augmentation")
    p.add_argument("--no_pretrained", action="store_true", help="train ResNet-18 from random weights")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def default_run_name(args):
    name = args.model
    if args.no_pretrained and args.model == "resnet18":
        name += "_scratch"
    if args.robust:
        name += "_robust"
    return name


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    lr = args.lr if args.lr is not None else (1e-3 if args.model == "cnn" else 3e-4)
    out_dir = Path(args.out_dir or f"outputs/{default_run_name(args)}")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, splits = get_loaders(
        args.data_dir, args.batch_size, args.img_size, args.robust, args.seed, args.num_workers
    )
    print(f"device={device}  train/val/test = "
          f"{len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}  robust={args.robust}")

    model = build_model(args.model, len(CLASSES), pretrained=not args.no_pretrained).to(device)
    print(f"model={args.model}  parameters={count_params(model):,}  lr={lr}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_f1, best_path = -1.0, out_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * y.numel()
            seen += y.numel()
        scheduler.step()

        val = evaluate_loader(model, val_loader, device)
        history["train_loss"].append(running / seen)
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["acc"])
        history["val_macro_f1"].append(val["macro_f1"])
        print(f"epoch {epoch:02d}/{args.epochs}  train_loss={running / seen:.4f}  "
              f"val_loss={val['loss']:.4f}  val_acc={val['acc']:.4f}  val_macro_f1={val['macro_f1']:.4f}")

        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            torch.save({
                "model_name": args.model,
                "state_dict": model.state_dict(),
                "classes": CLASSES,
                "img_size": args.img_size,
                "seed": args.seed,
                "robust": args.robust,
                "pretrained": not args.no_pretrained,
                "val_macro_f1": best_f1,
                "epoch": epoch,
            }, best_path)

    # ---- final, one-time test evaluation with the best checkpoint ----
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    test = evaluate_loader(model, test_loader, device)
    summary = {
        "run": default_run_name(args),
        "best_epoch": ckpt["epoch"],
        "best_val_macro_f1": best_f1,
        "test_acc": test["acc"],
        "test_macro_f1": test["macro_f1"],
        "parameters": count_params(model),
    }
    print("\nFINAL (test set, best-val checkpoint):", json.dumps(summary, indent=2))

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2))

    # ---- training curves ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history["val_macro_f1"], label="val macro-F1")
    ax[1].plot(history["val_acc"], label="val accuracy")
    ax[1].set_title("Validation"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=150)
    plt.close(fig)
    print(f"Saved checkpoint and plots to {out_dir}/")


if __name__ == "__main__":
    main()
