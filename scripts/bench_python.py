#!/usr/bin/env python3
"""Optional Python baseline benchmark for comparison with `turtle-detect --bench`.

Measures end-to-end single-image detection (including PIL decode from JPEG bytes)
for the original PyTorch model and/or the exported ONNX model via Ultralytics.

Requires `ultralytics` and, for `--backend onnx`, `onnxruntime`.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def collect_images(inputs: list[Path]) -> list[Path]:
    result: list[Path] = []
    for path in inputs:
        if path.is_dir():
            result.extend(p for p in sorted(path.rglob("*")) if p.suffix.lower() in IMAGE_EXTS)
        elif path.is_file():
            result.append(path)
    result = sorted(set(result))
    if not result:
        raise SystemExit(f"no images found in {inputs}")
    return result


def main() -> None:
    rust_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="image files or directories")
    parser.add_argument(
        "--backend",
        choices=["torch", "onnx"],
        default="torch",
        help="original PyTorch model or exported ONNX model",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="model path (defaults to best.pt or models/best.onnx depending on backend)",
    )
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    if args.model is None:
        if args.backend == "torch":
            args.model = rust_dir / "runs/detect/train/weights/best.pt"
        else:
            args.model = rust_dir / "models/best.onnx"
    model_path = args.model.resolve()
    if not model_path.exists():
        raise SystemExit(f"model not found: {model_path}")

    paths = collect_images(args.inputs)
    raw = [p.read_bytes() for p in paths]
    model = YOLO(str(model_path), task="detect" if args.backend == "onnx" else None)

    def run_once(data: bytes) -> None:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        model.predict(image, imgsz=args.imgsz, conf=args.conf, save=False, verbose=False)

    for _ in range(args.warmup):
        for data in raw:
            run_once(data)

    latencies_ms: list[float] = []
    started_all = time.perf_counter()
    for _ in range(args.iterations):
        for data in raw:
            started = time.perf_counter()
            run_once(data)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
    total_sec = time.perf_counter() - started_all

    latencies_ms.sort()

    def percentile(p: float) -> float:
        idx = round((p / 100.0) * (len(latencies_ms) - 1))
        return latencies_ms[min(max(idx, 0), len(latencies_ms) - 1)]

    result = {
        "backend": f"python+ultralytics+{args.backend}",
        "model": str(model_path),
        "images": len(paths),
        "runs": len(latencies_ms),
        "warmup": args.warmup,
        "mean_ms": sum(latencies_ms) / len(latencies_ms),
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "min_ms": latencies_ms[0],
        "max_ms": latencies_ms[-1],
        "throughput_img_s": len(latencies_ms) / total_sec,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"{result['backend']}: images={result['images']} runs={result['runs']} "
            f"mean={result['mean_ms']:.2f}ms p50={result['p50_ms']:.2f}ms "
            f"p95={result['p95_ms']:.2f}ms throughput={result['throughput_img_s']:.2f} img/s"
        )


if __name__ == "__main__":
    main()
