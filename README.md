# Surface Defect Inspector

Steel surface defect classification with ResNet-18, plus a robustness benchmark under lighting, blur and noise shifts, and Grad-CAM explanations.

Factory lighting and camera quality are never constant, yet most defect classifiers are only tested on clean images. This project trains a classifier on the **NEU-DET** steel surface dataset (6 defect types, 1,800 images), then measures how its accuracy changes under brightness, contrast, blur and noise corruptions at five severity levels, and tests whether corruption-aware augmentation closes the gap.

## What it does

- Trains a **custom 4-block CNN** baseline and a **fine-tuned ResNet-18**, and compares them with macro-F1 and confusion matrices.
- Runs a **robustness benchmark**: 4 corruption types x 5 severities, plotted as accuracy-vs-severity curves for every model.
- Retrains with **corruption-aware augmentation** (`--robust`) and reports before vs after.
- Generates **Grad-CAM** heatmaps (implemented from scratch with PyTorch hooks) to check whether the model looks at the defect.
- Measures **per-image inference latency**, with an optional ONNX Runtime comparison.

## Defect classes

`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches` (300 images each, 200x200 grayscale).

## Setup

```bash
pip install -r requirements.txt
```

Download the NEU surface defect database (for example from Kaggle) and unzip it into `data/NEU/`. The loader scans the folder recursively and reads the class from the file or folder name, so both the folder-per-class layout and the flat `Cr_1.bmp` style work. Check it:

```bash
python data.py --data_dir data/NEU
```

You should see 6 classes with 300 images each.

## Run it

```bash
# 1. Train (the best epoch is chosen on the validation set; the test set is used once at the end)
python train.py --model cnn      --data_dir data/NEU --epochs 30
python train.py --model resnet18 --data_dir data/NEU --epochs 15
python train.py --model resnet18 --data_dir data/NEU --epochs 15 --robust

# 2. Detailed test metrics + confusion matrix
python evaluate.py --ckpt outputs/resnet18/best.pt --data_dir data/NEU

# 3. Robustness benchmark (all models in one plot)
python robustness.py --data_dir data/NEU \
    --ckpts cnn=outputs/cnn/best.pt resnet18=outputs/resnet18/best.pt resnet18_robust=outputs/resnet18_robust/best.pt

# 4. Grad-CAM heatmaps
python gradcam.py --ckpt outputs/resnet18/best.pt --data_dir data/NEU

# 5. Inference latency (add --onnx for ONNX Runtime; needs: pip install onnx onnxruntime)
python benchmark.py --ckpt outputs/resnet18/best.pt
```

Optional ablation: `--no_pretrained` trains ResNet-18 from random weights, to show what transfer learning contributes.

## Method

**Split.** Stratified 70 / 15 / 15 train / val / test, fixed seed, so every script sees the same test images.

**Models.**
- `cnn`: four Conv-BatchNorm-ReLU-MaxPool blocks (32, 64, 128, 256 channels), global average pooling, dropout, linear layer.
- `resnet18`: ImageNet-pretrained, final layer replaced for 6 classes, all layers fine-tuned.

**Standard augmentation.** Random horizontal / vertical flip, rotation up to 15 degrees.

**Corruptions** (`corruptions.py`), applied to the test images only, severity 1 to 5:

| Corruption | What it imitates | How |
|---|---|---|
| brightness | under-exposure, dim lamp | pixel values multiplied by 0.8 down to 0.2 |
| contrast | haze, glare, dust | distance from the image mean multiplied by 0.8 down to 0.2 |
| blur | vibration, bad focus | Gaussian blur, sigma 0.5 up to 3.0 |
| noise | cheap sensor, low light | Gaussian noise, std 0.02 up to 0.18 |

**Robust training** (`--robust`) adds random brightness / contrast jitter, random Gaussian blur and random Gaussian noise during training.

**Grad-CAM.** The last convolutional feature maps are weighted by the average gradient of the predicted class score and summed, then passed through a ReLU and upsampled onto the image.

## Results

Running the scripts writes everything to `outputs/`:

| File | Content |
|---|---|
| `outputs/<run>/test_summary.json`, `metrics.json` | test accuracy, macro-F1, per-class F1 |
| `outputs/<run>/confusion_matrix.png` | confusion matrix |
| `outputs/<run>/curves.png` | training curves |
| `outputs/robustness/robustness_curves.png` | accuracy vs severity, every model |
| `outputs/robustness/robustness_table.md` | clean accuracy and accuracy at severity 5 |
| `outputs/<run>/gradcam.png` | Grad-CAM grid, 2 test images per class |
| `outputs/<run>/benchmark.json` | latency per image |

Paste your own tables and figures here after running the experiments.

## Limitations

- The robust augmentation ranges deliberately cover the test corruption ranges, so the improvement shows that targeted augmentation closes a known gap. It does not show generalisation to corruptions the model never saw.
- The corruptions are synthetic stand-ins for real camera and lighting changes.
- NEU-DET is small and relatively easy, so clean-image scores are close to the ceiling and differences between models are small. The robustness benchmark is where the models separate.
- One split and one seed. Differences of a few images on a 270-image test set are within noise.
- Grad-CAM is a qualitative check, not proof that the model reasons correctly.

## Project structure

```
data.py          dataset scan, stratified split, transforms, loaders
corruptions.py   brightness / contrast / blur / noise at 5 severities
models.py        custom CNN baseline and ResNet-18
utils.py         seeding, evaluation loop, checkpoint loading
train.py         training, best-epoch selection, final test evaluation
evaluate.py      per-class report and confusion matrix
robustness.py    corruption benchmark and plots
gradcam.py       Grad-CAM from scratch and heatmap grid
benchmark.py     latency measurement, optional ONNX Runtime
```
