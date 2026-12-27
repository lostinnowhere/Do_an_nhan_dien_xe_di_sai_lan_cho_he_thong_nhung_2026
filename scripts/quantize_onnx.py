"""Quantize ONNX YOLO sang INT8 để chạy nhẹ hơn trên CPU/ARM.

- dynamic (mặc định): đã kiểm chứng, mAP50 gần FP32.
- static: cần ảnh hiệu chuẩn, đang thử nghiệm (kiểm tra lại trước khi dùng).

Cần: pip install onnxruntime onnx (static thêm opencv-python numpy)
Dùng:
    python scripts/quantize_onnx.py --input yolo11n.onnx --output yolo11n.int8.onnx
    python scripts/quantize_onnx.py --mode static --input yolo11n.onnx \
      --output yolo11n.static.int8.onnx \
      --calibration-dir data/vehicle-detection-6c-t2/train/images \
      --calibration-list data/vehicle-detection-6c-t2/calibration.txt
    ./laneguard_cpp --model yolo11n.int8.onnx ...
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantize động hoặc tĩnh ONNX sang INT8")
    parser.add_argument("--input", type=Path, default=Path("yolo11n.onnx"))
    parser.add_argument("--output", type=Path, default=Path("yolo11n.int8.onnx"))
    parser.add_argument(
        "--mode",
        choices=["dynamic", "static"],
        default="dynamic",
        help="dynamic = không cần dữ liệu; static = cần ảnh hiệu chuẩn từ train",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        help="Thư mục ảnh hiệu chuẩn cho --mode static",
    )
    parser.add_argument("--calibration-count", type=int, default=100)
    parser.add_argument("--calibration-list", type=Path, help="Dùng toàn bộ danh sách tên ảnh train")
    parser.add_argument("--keep-edges", action="store_true",
                        help="Dynamic hỗn hợp: giữ Conv đầu, các đầu ra detect và DFL ở FP32")
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"Không tìm thấy model: {args.input}")
    if args.output.exists():
        parser.error(f"Đã có {args.output}; chọn tên khác")
    try:
        from onnxruntime.quantization import QuantType
    except ImportError as exc:
        raise SystemExit("Cần onnxruntime: pip install onnxruntime") from exc

    args.output.parent.mkdir(parents=True, exist_ok=True)
    import onnx

    model = onnx.load(args.input)
    opset = next(v.version for v in model.opset_import if v.domain in ("", "ai.onnx"))

    if args.mode == "static":
        if opset < 13:
            parser.error("QDQ theo kênh cần opset >=13; xuất FP32 lại với --opset 17")
        if args.keep_edges:
            parser.error("--keep-edges chỉ dùng cho dynamic")
        if args.calibration_dir is None or not args.calibration_dir.is_dir():
            raise SystemExit("--mode static cần --calibration-dir có ảnh")
        try:
            import cv2
            import numpy as np
            import onnxruntime as ort
            from onnxruntime.quantization import (
                CalibrationDataReader,
                QuantFormat,
                quantize_static,
            )
        except ImportError as exc:
            raise SystemExit(
                "Cần onnxruntime, onnx, opencv-python, numpy cho static quantization"
            ) from exc

        session = ort.InferenceSession(str(args.input), providers=["CPUExecutionProvider"])
        input_meta = session.get_inputs()[0]
        h, w = map(int, input_meta.shape[2:])
        if args.calibration_list:
            names = args.calibration_list.read_text().splitlines()
            if any(Path(name).name != name or not name for name in names):
                parser.error("Danh sách chỉ chứa tên ảnh trong thư mục train")
            image_paths = [args.calibration_dir / name for name in names]
        else:
            image_paths = sorted(args.calibration_dir.glob("*.jpg"))[:max(1, args.calibration_count)]
        if not image_paths:
            raise SystemExit(f"Không có ảnh .jpg trong {args.calibration_dir}")

        def preprocess(path: Path) -> np.ndarray:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Ảnh hiệu chuẩn lỗi: {path}")
            height, width = image.shape[:2]
            scale = min(w / width, h / height)
            new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
            pad_x, pad_y = (w - new_w) // 2, (h - new_h) // 2
            canvas = np.full((h, w, 3), 114, dtype=np.uint8)
            canvas[int(pad_y) : int(pad_y) + new_h, int(pad_x) : int(pad_x) + new_w] = (
                cv2.resize(image, (new_w, new_h))
            )
            blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
            return np.transpose(blob, (2, 0, 1))[None]

        class ImageReader(CalibrationDataReader):
            def __init__(self) -> None:
                self._items = ({input_meta.name: preprocess(path)} for path in image_paths)

            def get_next(self):
                return next(self._items, None)

        quantize_static(
            str(args.input),
            str(args.output),
            ImageReader(),
            op_types_to_quantize=["Conv"],
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
        )
        note = f"static, hiệu chuẩn {len(image_paths)} ảnh"
        print(
            "CẢNH BÁO: static PTQ là thử nghiệm (đã có trường hợp model cho 0 "
            "detection). Kiểm tra bằng scripts/evaluate_yolo.py trước khi dùng."
        )
    else:
        from onnxruntime.quantization import quantize_dynamic

        excluded = []
        if args.keep_edges:
            conv = [node.name for node in model.graph.node if node.op_type == "Conv"]
            excluded = [conv[0], *(name for name in conv if name.endswith(".2/Conv") or "/dfl/" in name)]
            if len(excluded) != 8:
                parser.error("Không nhận diện đủ 8 lớp biên YOLO11n")
            print("FP32:", excluded)
        quantize_dynamic(
            str(args.input),
            str(args.output),
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=False,
            nodes_to_exclude=excluded,
        )
        note = "dynamic"

    onnx.checker.check_model(str(args.output))
    before = args.input.stat().st_size
    after = args.output.stat().st_size
    print(
        f"Đã quantize ({note}): {args.input} ({before / 1e6:.1f} MB) -> "
        f"{args.output} ({after / 1e6:.1f} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
