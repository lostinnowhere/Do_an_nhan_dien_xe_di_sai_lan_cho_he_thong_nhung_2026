#!/usr/bin/env python3
"""Đánh giá YOLO (.pt hoặc .onnx) trên tập kiểm thử/xác thực và ghi JSON/CSV.

Tỷ lệ đúng (Precision) và tỷ lệ phát hiện (Recall) do bộ kiểm định chọn theo
đường cong; --op-metrics đánh giá ở ngưỡng tin cậy cố định. Dùng bộ kiểm định
Ultralytics để cùng thang đo với lúc huấn luyện.

Ví dụ:
    python scripts/evaluate_yolo.py \
        --weights models/yolo11n_6c.pt \
        --data data/vehicle-detection-6c/data.yaml --split test \
        --output results/eval_yolo11n_6c.json
    python scripts/evaluate_yolo.py \
        --weights models/yolo11n_6c_640.onnx ... --device cpu
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _metrics_payload(weights: Path, metrics, split: str, conf: float, imgsz: int, device: str) -> dict:
    box = metrics.box
    precision = float(box.mp)
    recall = float(box.mr)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    names = metrics.names if isinstance(metrics.names, dict) else dict(enumerate(metrics.names))
    per_class = {}
    def _as_list(value):
        if value is None:
            return []
        return [float(item) for item in value]

    maps = _as_list(getattr(box, "maps", None))
    p_cls = _as_list(getattr(box, "p", None))
    r_cls = _as_list(getattr(box, "r", None))
    ap50_cls = _as_list(getattr(box, "ap50", None))
    for index, class_id in enumerate(sorted(int(key) for key in names)):
        name = names[class_id]
        entry = {}
        if index < len(maps):
            entry["mAP50-95"] = round(float(maps[index]), 4)
        if index < len(p_cls):
            entry["precision"] = round(float(p_cls[index]), 4)
        if index < len(r_cls):
            entry["recall"] = round(float(r_cls[index]), 4)
        if index < len(ap50_cls):
            entry["mAP50"] = round(float(ap50_cls[index]), 4)
        per_class[name] = entry
    return {
        "weights": weights.name,
        "split": split,
        "imgsz": imgsz,
        "conf": conf,
        "device": device,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50-95": round(float(box.map), 4),
        "per_class": per_class,
    }


def _dataset_split(data_yaml: Path, split: str) -> Path:
    """Trả về thư mục ảnh của tập dữ liệu theo data.yaml."""
    import yaml

    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    key = "val" if split == "valid" else split
    value = payload.get(key) or (payload.get("val") if key == "val" else None)
    if not value:
        raise SystemExit(f"data.yaml không có split {key!r}")
    root = Path(payload.get("path") or data_yaml.parent)
    images = Path(value)
    return images if images.is_absolute() else root / images


def _count_mape(model, data_yaml: Path, split: str, imgsz: int, conf: float, device: str) -> dict:
    """MAPE đếm xe theo lớp: số khung bao dự đoán (ở ngưỡng tin cậy vận hành) so với số hộp nhãn thật.

    Giống công thức MAPE trong báo cáo tham chiếu (sai số số lượng xe),
    nhưng đếm trên toàn bộ tập ảnh thay vì một video.
    """
    from collections import Counter

    images_dir = _dataset_split(data_yaml, split)
    labels_dir = images_dir.parent / "labels"
    names = model.names
    gt = Counter()
    for label_file in labels_dir.glob("*.txt"):
        for line in label_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                class_id = int(line.split()[0])
                gt[names[class_id]] += 1

    pred = Counter()
    for result in model.predict(
        source=str(images_dir), imgsz=imgsz, conf=conf, device=device, stream=True, verbose=False
    ):
        for class_id in result.boxes.cls.tolist():
            pred[names[int(class_id)]] += 1

    per_class = {}
    errors = []
    for name in sorted(gt):
        truth = gt[name]
        if truth == 0:
            continue
        error = abs(pred.get(name, 0) - truth) / truth
        errors.append(error)
        per_class[name] = {
            "ground_truth": truth,
            "predicted": pred.get(name, 0),
            "error": round(error, 4),
        }
    mape = sum(errors) / len(errors) if errors else 0.0
    return {
        "conf": conf,
        "mape": round(mape, 4),
        "accuracy": round(1.0 - mape, 4),
        "per_class": per_class,
    }


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter)


def _operating_metrics(
    model,
    data_yaml: Path,
    split: str,
    imgsz: int,
    conf: float,
    device: str,
    iou_match: float = 0.5,
    nms_iou: float = 0.7,
    square: bool = False,
    augment: bool = False,
) -> dict:
    """Tỷ lệ đúng/tỷ lệ phát hiện/F1 toàn tập tại đúng ngưỡng tin cậy vận hành, ghép tham lam theo IoU ≥ iou_match."""
    from collections import Counter, defaultdict

    from PIL import Image

    images_dir = _dataset_split(data_yaml, split)
    labels_dir = images_dir.parent / "labels"
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    gt: dict[str, dict[int, list[tuple[float, float, float, float]]]] = {}
    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file():
            continue
        stem = image_path.stem
        label_file = labels_dir / f"{stem}.txt"
        with Image.open(image_path) as img:
            width, height = img.size
        per_class: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
        if label_file.is_file():
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls = int(float(parts[0]))
                x, y, w, h = (float(v) for v in parts[1:])
                per_class[cls].append((
                    (x - w / 2) * width, (y - h / 2) * height,
                    (x + w / 2) * width, (y + h / 2) * height,
                ))
        gt[stem] = per_class

    stats = {cid: Counter() for cid in sorted(names)}
    per_image = []
    for result in model.predict(
        source=str(images_dir), imgsz=imgsz, conf=conf, iou=nms_iou, rect=not square,
        device=device, stream=True, verbose=False, augment=augment,
    ):
        stem = Path(result.path).stem
        gt_for_image = gt.pop(stem)
        pred_by_class: dict[int, list[tuple[float, tuple[float, float, float, float]]]] = defaultdict(list)
        boxes = result.boxes
        if boxes is not None and len(boxes):
            for xyxy, cls, score in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
                pred_by_class[int(cls)].append((float(score), tuple(float(v) for v in xyxy)))
        image_counts = {}
        for cid, counter in stats.items():
            gts = list(gt_for_image.get(cid, []))
            matched = [False] * len(gts)
            counter["gt"] += len(gts)
            preds = sorted(pred_by_class.get(cid, []), key=lambda item: item[0], reverse=True)
            for _score, box in preds:
                best_i, best_iou = -1, iou_match
                for idx, gbox in enumerate(gts):
                    if matched[idx]:
                        continue
                    iou = _box_iou(box, gbox)
                    if iou >= best_iou:
                        best_i, best_iou = idx, iou
                if best_i >= 0:
                    matched[best_i] = True
                    counter["tp"] += 1
                else:
                    counter["fp"] += 1
            counter["fn"] += matched.count(False)
            image_counts[cid] = (sum(matched), len(preds) - sum(matched), matched.count(False), len(gts))
        per_image.append(image_counts)

    if gt:
        raise ValueError(f"Thiếu kết quả cho {len(gt)} ảnh")
    tp = sum(s["tp"] for s in stats.values())
    fp = sum(s["fp"] for s in stats.values())
    fn = sum(s["fn"] for s in stats.values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    per_class = {}
    for cid, s in stats.items():
        p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
        r = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
        per_class[names[cid]] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r) if p + r else 0.0, 4),
            "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
        }
    return {
        "conf": conf,
        "match_iou": iou_match,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
        "per_class": per_class,
        "per_image": per_image,
    }


def count_from_matches(metrics: dict) -> dict:
    """Tận dụng lượt dự đoán đã ghép cặp: số khung bao dự đoán = TP (đúng) + FP (sai)."""
    classes = {}
    errors = []
    for name, row in metrics["per_class"].items():
        truth = row["tp"] + row["fn"]
        if truth:
            predicted = row["tp"] + row["fp"]
            error = abs(predicted - truth) / truth
            errors.append(error)
            classes[name] = {"ground_truth": truth, "predicted": predicted, "error": round(error, 4)}
    mape = sum(errors) / len(errors) if errors else 0.0
    return {"conf": metrics["conf"], "mape": round(mape, 4),
            "accuracy": round(1 - mape, 4), "per_class": classes}


def average_predictions(model, paths, six_views=False):
    """Average aligned YOLO11 outputs, optionally pooling three sizes and their mirrors before NMS."""
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO

    members = []
    for path in paths:
        other = YOLO(str(path), task="detect")
        if other.names != model.names or other.model.stride.tolist() != model.model.stride.tolist():
            raise ValueError("Các mô hình phải có cùng thứ tự lớp và stride")
        members.append(other.model.eval().fuse(verbose=False))

    def average(x, first, augment):
        if not members:
            return first.clone()
        total = first.clone()
        for member in members:
            param = next(member.parameters())
            if param.device != x.device or param.dtype != x.dtype:
                member.to(x)
            pred = member(x, augment=augment)[0]
            if pred.shape != total.shape:
                raise ValueError("Kích thước đầu ra không khớp")
            total.add_(pred)
        return total.div_(len(members) + 1)

    def combine(module, args, kwargs, output):
        x = args[0]
        views = [average(x, output[0], kwargs.get("augment", False))]
        if six_views:
            width = x.shape[-1]
            for size in (width, width - 128, width - 256):
                scaled = x if size == width else F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
                for mirror in (False, True):
                    if size == width and not mirror:
                        continue
                    image = scaled.flip(3) if mirror else scaled
                    # Call forward directly so this hook does not recursively run on each view.
                    pred = average(image, module.forward(image)[0], False)
                    pred[:, :4] *= width / size
                    if mirror:
                        pred[:, 0] = width - pred[:, 0]
                    views.append(pred)
        return (torch.cat(views, dim=2) if six_views else views[0], *output[1:])

    model.model.register_forward_hook(combine, with_kwargs=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Đánh giá YOLO trên tập kiểm thử/xác thực")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/vehicle-detection-6c/data.yaml")
    parser.add_argument("--split", choices=["val", "valid", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--device", default=None,
                        help="0, cpu,... (mặc định: dùng GPU nếu có, nếu không dùng CPU)")
    parser.add_argument("--count-mape", action="store_true",
                        help="thêm MAPE (sai số đếm xe theo lớp); độ chính xác = 1 - MAPE")
    parser.add_argument("--count-conf", type=float, default=0.25)
    parser.add_argument("--op-metrics", action="store_true",
                        help="thêm tỷ lệ đúng/tỷ lệ phát hiện/F1 toàn tập tại đúng ngưỡng --count-conf, ghép theo IoU 0,5")
    parser.add_argument("--square", action="store_true", help="Dùng cùng đầu vào vuông cho PyTorch và ONNX")
    parser.add_argument("--tta", action="store_true", help="Suy luận đa tỷ lệ và lật ảnh với YOLO11 PyTorch")
    parser.add_argument("--average-with", type=Path, nargs="+", help="Các trọng số YOLO11n cùng lưới để lấy trung bình dự đoán")
    parser.add_argument("--six-views", action="store_true", help="Ba cỡ ảnh vuông cách nhau 128 pixel, mỗi cỡ thêm bản lật ngang")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tta and args.weights.suffix != ".pt":
        parser.error("--tta cần trọng số PyTorch")
    if args.six_views and (args.tta or not args.square or args.imgsz < 320 or args.imgsz % 32 or args.weights.suffix != ".pt"):
        parser.error("--six-views cần .pt, --square, imgsz ≥ 320 chia hết cho 32 và tắt --tta")
    if args.average_with and any(p.suffix != ".pt" or not p.is_file() for p in [args.weights, *args.average_with]):
        parser.error("--average-with cần các tệp trọng số PyTorch")

    import torch
    from ultralytics import YOLO

    if not args.weights.is_file():
        raise SystemExit(f"Không tìm thấy tệp trọng số: {args.weights}")
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(args.weights), task="detect")
    if args.average_with or args.six_views:
        average_predictions(model, args.average_with or [], args.six_views)
    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        conf=args.conf,
        iou=args.iou,
        augment=args.tta,
        device=device,
        verbose=False,
        plots=False,
        **({"rect": False} if args.square else {}),
    )
    payload = _metrics_payload(args.weights, metrics, args.split, args.conf, args.imgsz, device)
    payload.update(path=str(args.weights), sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                   bytes=args.weights.stat().st_size, nms_iou=args.iou, square=args.square, tta=args.tta, batch=args.batch)
    if args.average_with:
        payload["average_with"] = [
            {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.average_with
        ]
    if args.six_views:
        payload["six_views"] = [args.imgsz, args.imgsz - 128, args.imgsz - 256]
    if args.op_metrics or ((args.tta or args.average_with or args.six_views) and args.count_mape):
        payload["op_metrics"] = _operating_metrics(
            model, args.data, args.split, args.imgsz, args.count_conf, device,
            nms_iou=args.iou, square=args.square, augment=args.tta,
        )
        backend = model.predictor.model.backend
        if hasattr(backend, "session"):
            payload["providers"] = backend.session.get_providers()
            payload["tensor"] = backend.session.get_inputs()[0].shape
    if args.count_mape:
        payload["count_mape"] = count_from_matches(payload["op_metrics"]) if "op_metrics" in payload else _count_mape(
            model, args.data, args.split, args.imgsz, args.count_conf, device
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "precision", "recall", "mAP50", "mAP50-95"])
        for name, values in payload["per_class"].items():
            writer.writerow([
                name,
                values.get("precision", ""),
                values.get("recall", ""),
                values.get("mAP50", ""),
                values.get("mAP50-95", ""),
            ])
    print(json.dumps({k: v for k, v in payload.items() if k != "per_class"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
