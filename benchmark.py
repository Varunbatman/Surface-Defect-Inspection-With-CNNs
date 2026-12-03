"""
benchmark.py
------------
How fast is one prediction? Measures per-image latency (batch size 1) after a warm-up.

Example
  python benchmark.py --ckpt outputs/resnet18/best.pt
  python benchmark.py --ckpt outputs/resnet18/best.pt --onnx      # optional: also time ONNX Runtime on CPU
                                                                   # (needs: pip install onnx onnxruntime)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from utils import count_params, get_device, load_checkpoint


def summarize(times_ms):
    t = np.array(times_ms)
    return {"mean_ms": float(t.mean()), "median_ms": float(np.median(t)),
            "p95_ms": float(np.percentile(t, 95)), "std_ms": float(t.std())}


@torch.no_grad()
def time_torch(model, device, img_size, warmup, runs):
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return summarize(times)


def time_onnx(model, img_size, out_dir, warmup, runs):
    import onnxruntime as ort
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    path = str(out_dir / "model.onnx")
    try:
        torch.onnx.export(model, dummy, path, input_names=["image"], output_names=["logits"],
                          opset_version=17, dynamo=False)
    except TypeError:                       # older torch has no `dynamo` argument
        torch.onnx.export(model, dummy, path, input_names=["image"], output_names=["logits"],
                          opset_version=17)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = dummy.numpy()
    for _ in range(warmup):
        sess.run(None, {"image": inp})
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        sess.run(None, {"image": inp})
        times.append((time.perf_counter() - start) * 1000)
    # sanity check: ONNX output should match PyTorch output
    with torch.no_grad():
        diff = float(np.abs(model(dummy).numpy() - sess.run(None, {"image": inp})[0]).max())
    result = summarize(times)
    result["max_abs_diff_vs_torch"] = diff
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--onnx", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.ckpt).parent
    results = {}

    model, ckpt = load_checkpoint(args.ckpt, torch.device("cpu"))
    img_size = ckpt["img_size"]
    results["model"] = ckpt["model_name"]
    results["parameters"] = count_params(model)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    results["cpu_torch"] = time_torch(model, torch.device("cpu"), img_size, args.warmup, args.runs)
    print(f"{ckpt['model_name']}  params={results['parameters']:,}")
    print(f"CPU (PyTorch): {results['cpu_torch']['mean_ms']:.2f} ms/image "
          f"(median {results['cpu_torch']['median_ms']:.2f}, p95 {results['cpu_torch']['p95_ms']:.2f})")

    if torch.cuda.is_available():
        gpu = get_device("cuda")
        model_gpu, _ = load_checkpoint(args.ckpt, gpu)
        results["gpu_torch"] = time_torch(model_gpu, gpu, img_size, args.warmup, args.runs)
        print(f"GPU (PyTorch): {results['gpu_torch']['mean_ms']:.2f} ms/image")

    if args.onnx:
        try:
            model_cpu, _ = load_checkpoint(args.ckpt, torch.device("cpu"))
            results["cpu_onnx"] = time_onnx(model_cpu, img_size, out_dir, args.warmup, args.runs)
            print(f"CPU (ONNX Runtime): {results['cpu_onnx']['mean_ms']:.2f} ms/image "
                  f"(max diff vs PyTorch {results['cpu_onnx']['max_abs_diff_vs_torch']:.2e})")
        except Exception as e:   # missing package or export problem: report and carry on
            print(f"ONNX step skipped: {e}\n(install with: pip install onnx onnxruntime)")

    (out_dir / "benchmark.json").write_text(json.dumps(results, indent=2))
    print(f"Saved {out_dir / 'benchmark.json'}")


if __name__ == "__main__":
    main()
