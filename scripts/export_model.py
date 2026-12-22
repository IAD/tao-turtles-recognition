#!/usr/bin/env python3
"""Export the YOLO11 .pt checkpoint to ONNX for the Rust service.

This is a development-time helper only; the Rust service never runs Python.
Requires `ultralytics` (and therefore PyTorch/onnx) in the active environment.

Example:
    python scripts/export_model.py \
        --pt runs/detect/train/weights/best.pt \
        --out models/best.onnx \
        --imgsz 640
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pt",
        type=Path,
        default=project_dir / "runs/detect/train/weights/best.pt",
        help="source YOLO .pt checkpoint",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=project_dir / "models/best.onnx",
        help="destination ONNX model path",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="static model input size")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset")
    parser.add_argument("--no-simplify", action="store_true", help="disable onnxslim")
    args = parser.parse_args()

    from ultralytics import YOLO

    pt_path = args.pt.resolve()
    out_path = args.out.resolve()
    if not pt_path.exists():
        raise SystemExit(f"checkpoint not found: {pt_path}")

    model = YOLO(str(pt_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=not args.no_simplify,
            dynamic=False,
        )
    ).resolve()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if exported != out_path:
        shutil.copy2(exported, out_path)
    print(f"ONNX model saved to {out_path}")


if __name__ == "__main__":
    main()
