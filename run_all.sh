#!/usr/bin/env bash
# Runs the whole project in order. Usage: bash run_all.sh data/NEU
set -e
D=${1:-data/NEU}
python data.py --data_dir "$D"
python train.py --model cnn      --data_dir "$D" --epochs 30
python train.py --model resnet18 --data_dir "$D" --epochs 15
python train.py --model resnet18 --data_dir "$D" --epochs 15 --robust
for r in cnn resnet18 resnet18_robust; do
  python evaluate.py --ckpt outputs/$r/best.pt --data_dir "$D"
done
python robustness.py --data_dir "$D" --ckpts cnn=outputs/cnn/best.pt resnet18=outputs/resnet18/best.pt resnet18_robust=outputs/resnet18_robust/best.pt
python gradcam.py --ckpt outputs/resnet18/best.pt --data_dir "$D"
python benchmark.py --ckpt outputs/resnet18/best.pt
