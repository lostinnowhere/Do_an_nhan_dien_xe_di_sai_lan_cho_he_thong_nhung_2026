#!/usr/bin/env python3
"""Xuất mô hình YOLO11n 6 lớp sang ONNX dạng FP32 (số thực 32 bit; mặc định kích thước ảnh 640, lô 1 ảnh).

Sau bước này dùng scripts/quantize_onnx.py để tạo bản INT8 (số nguyên 8 bit).

Ví dụ:
    python scripts/export_onnx.py \
        --weights models/yolo11n_6c.pt \
        --output models/yolo11n_6c_640.onnx --imgsz 640
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Xuất mô hình YOLO sang ONNX dạng FP32")
    parser.add_argument("--weights", type=Path, default=ROOT / "models/yolo11n_6c.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "models/yolo11n_6c_640.onnx")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640], help="Chiều cao H hoặc H W (cao × rộng), bội số của 32")
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args()

    from ultralytics import YOLO

    if not args.weights.is_file():
        raise SystemExit(f"Không tìm thấy tệp trọng số: {args.weights}")
    if len(args.imgsz) not in (1, 2) or any(n < 32 or n % 32 for n in args.imgsz):
        parser.error("--imgsz cần H hoặc H W (cao × rộng), bội số dương của 32")
    if args.output.exists():
        parser.error(f"Đã có {args.output}; dùng tên mới để giữ kết quả cũ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Ultralytics ghi cùng tên bên cạnh .pt; cô lập để tránh ghi đè lần xuất khác.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        model = YOLO(shutil.copy2(args.weights, tmp))
        exported = Path(model.export(
            format="onnx", imgsz=args.imgsz, batch=1, dynamic=False,
            simplify=True, opset=args.opset, device="cpu",
        ))
        shutil.copy2(exported, args.output)
    print(f"Đã xuất ONNX FP32: {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
