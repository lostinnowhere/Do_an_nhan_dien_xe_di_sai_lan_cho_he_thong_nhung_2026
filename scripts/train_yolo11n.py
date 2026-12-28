#!/usr/bin/env python3
"""Tinh chỉnh YOLO11n 6 lớp xe phổ biến tại Việt Nam.

Lớp: bicycle (xe đạp), bus (xe buýt), car (ô tô con), motorbike (xe máy),
truck (xe tải), van (xe van). Dữ liệu tạo bởi scripts/prepare_dataset.py từ
bộ Kaggle vehicle-detection-dataset (đã bỏ lớp rickshaw — xe lam/ba bánh).

Ví dụ:
    python scripts/train_yolo11n.py \
        --data data/vehicle-detection-6c/data.yaml \
        --epochs 30 --imgsz 640 --batch 16 --device 0 \
        --project runs/lane_v2 --name yolo11n_6c

Chạy dài nên chạy nền để terminal không bị treo:
    systemd-run --user --unit=yolo-train --collect \
        --property=StandardOutput=append:$PWD/runs/train.log \
        --property=StandardError=append:$PWD/runs/train.log \
        .venv/bin/python scripts/train_yolo11n.py ... --cache ram
Theo dõi: tail -f runs/train.log; dừng: systemctl --user stop yolo-train
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fake_int8(x, *, weight: bool):
    """Mô phỏng ConvInteger: trọng số W dạng số nguyên có dấu 8 bit (s8) theo kênh đầu ra, đầu vào X dạng số nguyên không dấu 8 bit (u8) theo từng ảnh (lô triển khai = 1)."""
    import torch

    with torch.no_grad():
        values = x.float()
        lo, hi = torch.aminmax(values.flatten(1), dim=1)
        if weight:
            scale = (torch.maximum(-lo, hi) / 127).clamp_min(1e-8)[:, None, None, None]
            rounded = (values / scale).round_().clamp_(-127, 127) * scale
        else:
            lo = lo.clamp_max(0)
            scale = ((hi.clamp_min(0) - lo) / 255).clamp_min(1e-8)
            zero = (-lo / scale).round()[:, None, None, None]
            scale = scale[:, None, None, None]
            rounded = (values / scale).round_().add_(zero).clamp_(0, 255).sub_(zero) * scale
    # Straight-through estimator: lan truyền gradient qua phép làm tròn.
    return x + (rounded.to(x.dtype) - x).detach()


def _qat_conv(layer, x):
    return layer._conv_forward(fake_int8(x, weight=False), fake_int8(layer.weight, weight=True), layer.bias)


def enable_qat(trainer):
    """Chỉ thay bước lan truyền xuôi của bản học sau khi tạo trọng số trung bình động (EMA); tệp trọng số lưu tạm (checkpoint) vẫn là YOLO chuẩn."""
    from types import MethodType

    from torch import nn

    layers = [m for m in trainer.model.modules() if isinstance(m, nn.Conv2d) and m.weight.requires_grad]
    if not layers or trainer.ema is None:
        raise RuntimeError("QAT cần Conv2d đang học và EMA riêng")
    for layer in layers:
        layer.forward = MethodType(_qat_conv, layer)
    note = f"Lượng tử hóa giả W8A8 động + STE: {len(layers)} lớp Conv2d; xác thực/tệp trọng số = EMA số thực"
    (Path(trainer.save_dir) / "qat.txt").write_text(note + "\n")
    print(note)


def main() -> int:
    parser = argparse.ArgumentParser(description="Tinh chỉnh YOLO11n 6 lớp")
    parser.add_argument("--model", type=Path, default=ROOT / "models/yolo11n.pt")
    parser.add_argument("--data", type=Path, default=ROOT / "data/vehicle-detection-6c/data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=ROOT / "runs/lane_v2")
    parser.add_argument("--name", default="yolo11n_6c")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--lr0", type=float, default=None, help="tốc độ học ban đầu")
    parser.add_argument("--cos-lr", action="store_true", help="lịch giảm tốc độ học theo hàm côsin")
    parser.add_argument("--optimizer", default=None,
                        help="bộ tối ưu (AdamW, SGD hoặc auto tự chọn)")
    parser.add_argument("--lrf", type=float, default=None, help="tỉ lệ tốc độ học cuối / tốc độ học đầu")
    parser.add_argument("--warmup-epochs", type=float, default=None, help="số vòng khởi động")
    parser.add_argument("--warmup-bias-lr", type=float, default=None, help="tốc độ học cho hệ số lệch trong lúc khởi động")
    parser.add_argument("--qat-int8", action="store_true",
                        help="mô phỏng lượng tử hóa W8A8 khi huấn luyện; xuất EMA sang ONNX rồi lượng tử hóa động")
    parser.add_argument("--cache", choices=["ram", "disk"], default=None,
                        help="lưu ảnh vào bộ nhớ đệm (ram: tránh dừng đọc đĩa)")
    parser.add_argument("--mosaic", type=float, default=None, help="tỉ lệ ghép ảnh Mosaic")
    parser.add_argument("--mixup", type=float, default=None, help="tỉ lệ trộn cặp ảnh MixUp")
    parser.add_argument("--degrees", type=float, default=None)
    parser.add_argument("--fliplr", type=float, default=None)
    parser.add_argument("--flipud", type=float, default=None)
    parser.add_argument("--close-mosaic", type=int, default=None,
                        help="vòng tắt ghép ảnh Mosaic trước khi kết thúc")
    args = parser.parse_args()

    from ultralytics import YOLO

    if not args.data.is_file():
        raise SystemExit(f"Không tìm thấy data.yaml: {args.data}")
    model = YOLO(str(args.model))
    if args.qat_int8:
        if args.model.suffix != ".pt" or "," in args.device:
            parser.error("--qat-int8 cần tệp trọng số .pt và một thiết bị")
        model.add_callback("on_train_start", enable_qat)
    extra = {}
    if args.lr0 is not None:
        extra["lr0"] = args.lr0
    if args.cos_lr:
        extra["cos_lr"] = True
    if args.optimizer is not None:
        extra["optimizer"] = args.optimizer
    if args.lrf is not None:
        extra["lrf"] = args.lrf
    if args.warmup_epochs is not None:
        extra["warmup_epochs"] = args.warmup_epochs
    if args.warmup_bias_lr is not None:
        extra["warmup_bias_lr"] = args.warmup_bias_lr
    if args.cache is not None:
        extra["cache"] = args.cache
    if args.mosaic is not None:
        extra["mosaic"] = args.mosaic
    if args.mixup is not None:
        extra["mixup"] = args.mixup
    if args.degrees is not None:
        extra["degrees"] = args.degrees
    if args.fliplr is not None:
        extra["fliplr"] = args.fliplr
    if args.flipud is not None:
        extra["flipud"] = args.flipud
    if args.close_mosaic is not None:
        extra["close_mosaic"] = args.close_mosaic
    result = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=args.exist_ok,
        plots=True,
        **extra,
    )
    save_dir = Path(result.save_dir)
    print(f"Đã lưu lượt chạy: {save_dir}")
    print(f"Trọng số tốt nhất: {save_dir / 'weights' / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
