#!/usr/bin/env python3
"""Chuyển bộ Kaggle vehicle-detection-dataset (7 lớp) sang bộ 6 lớp xe cho dự án.

- Bỏ lớp `rickshaw` (xe lam/ba bánh, không phổ biến tại Việt Nam): xóa khung bao
  rickshaw khỏi ảnh có nhiều lớp, loại ảnh chỉ có mỗi rickshaw.
- Giữ nguyên 6 lớp: bicycle (xe đạp), bus (xe buýt), car (ô tô con),
  motorbike (xe máy), truck (xe tải), van (xe van).
- Ảnh gốc dùng liên kết tượng trưng (symlink), chỉ ghi lại nhãn (label) và data.yaml.
- Kiểm tra nhãn (5 trường, mã lớp hợp lệ, tọa độ chuẩn hóa, khung bao có diện tích
  dương, không vượt biên). Bỏ khung bao trùng hệt nhau ở tập huấn luyện (train);
  giữ nguyên tập xác thực (valid) và tập kiểm thử (test).
- `--extra-manifest`: trộn thêm ảnh bên ngoài chỉ vào tập huấn luyện từ tệp kê khai
  CSV (manifest; cột: image_path,source_image_id,source,license,annotation_version,
  camera_session,split,class_name,x1,y1,x2,y2; tọa độ theo điểm ảnh).
- Ghi `dataset_manifest.json` và `class_counts.json` vào thư mục đích.

Cách dùng:
    python scripts/prepare_dataset.py \
        --src data/vehicle-detection --dst data/vehicle-detection-6c

    python scripts/prepare_dataset.py \
        --src data/vehicle-detection --dst data/vehicle-detection-6c-v2 \
        --extra-manifest data/mio-tcd-extra/manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, OrderedDict
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

KEEP = ["bicycle", "bus", "car", "motorbike", "truck", "van"]
SRC_NAMES = ["bicycle", "bus", "car", "motorbike", "rickshaw", "truck", "van"]
DROP_INDEX = SRC_NAMES.index("rickshaw")
NEW_INDEX = {SRC_NAMES.index(name): i for i, name in enumerate(KEEP)}
SPLITS = {"train": "train", "valid": "valid", "test": "test"}
CLASS_IDS = {name: index for index, name in enumerate(KEEP)}
EXTERNAL_CLASS_MAP = {
    "bicycle": "bicycle",
    "bus": "bus",
    "car": "car",
    "motorbike": "motorbike",
    "motorcycle": "motorbike",
    "truck": "truck",
    "articulated_truck": "truck",
    "single_unit_truck": "truck",
    "van": "van",
    "work_van": "van",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ORIGINAL_SOURCE = {
    "name": "ai-traffic-system (Roboflow)",
    "url": "https://universe.roboflow.com/object-detection-sn8ac/ai-traffic-system/dataset/1",
    "license": "CC BY 4.0",
    "note": "Ảnh được đổi cỡ thành 640x640 (kéo giãn); bỏ lớp rickshaw; giữ nguyên cách chia tập gốc.",
}


def parse_label_line(line: str) -> tuple[int, float, float, float, float]:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError("cần đúng 5 trường")
    class_id = int(float(parts[0]))
    if class_id not in range(len(KEEP)):
        raise ValueError(f"mã lớp ngoài phạm vi: {class_id}")
    x, y, w, h = (float(value) for value in parts[1:])
    if not all(math.isfinite(value) for value in (x, y, w, h)):
        raise ValueError("toạ độ không hữu hạn")
    if w <= 0 or h <= 0:
        raise ValueError("khung bao không có diện tích dương")
    if not all(0.0 <= value <= 1.0 for value in (x, y, w, h)):
        raise ValueError("toạ độ ngoài [0, 1]")
    eps = 1e-6
    if (
        x - w / 2 < -eps
        or y - h / 2 < -eps
        or x + w / 2 > 1 + eps
        or y + h / 2 > 1 + eps
    ):
        raise ValueError("khung bao vượt biên ảnh")
    return class_id, x, y, w, h


def convert_split(
    src_split: Path,
    dst_split: Path,
    split_name: str,
    dedupe_boxes: bool = True,
) -> tuple[int, int, int, int, Counter[int], dict]:
    images_out = dst_split / "images"
    labels_out = dst_split / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    n_images = n_boxes = n_dropped = 0
    n_invalid = n_dup_removed = n_dup_kept = n_empty = 0
    counts: Counter[int] = Counter()
    skipped_only_rickshaw = 0

    for label_file in sorted((src_split / "labels").glob("*.txt")):
        lines = [ln.strip() for ln in label_file.read_text().splitlines() if ln.strip()]
        parsed = []
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                n_invalid += 1
                continue
            try:
                cls = int(float(parts[0]))
            except ValueError:
                n_invalid += 1
                continue
            parsed.append((cls, ln, parts[1:]))

        kept = []
        for cls, raw, rest in parsed:
            if cls == DROP_INDEX:
                n_dropped += 1
                continue
            if cls in NEW_INDEX:
                kept.append((NEW_INDEX[cls], raw, rest))

        if not kept and parsed:
            skipped_only_rickshaw += 1
            continue

        stem = label_file.stem
        src_img = src_split / "images" / f"{stem}.jpg"
        if not src_img.exists():
            candidates = list((src_split / "images").glob(f"{stem}.*"))
            if not candidates:
                n_invalid += 1
                continue
            src_img = candidates[0]

        out_lines = []
        seen: set[tuple[int, float, float, float, float]] = set()
        valid_boxes = []
        for new_cls, raw, rest in kept:
            parts = [str(new_cls), *rest]
            line = " ".join(parts)
            try:
                class_id, x, y, w, h = parse_label_line(line)
            except ValueError:
                n_invalid += 1
                continue
            key = (class_id, round(x, 6), round(y, 6), round(w, 6), round(h, 6))
            if key in seen:
                if dedupe_boxes:
                    n_dup_removed += 1
                    continue
                n_dup_kept += 1
            seen.add(key)
            original_line = " ".join([str(new_cls), *rest])
            valid_boxes.append(original_line)
            counts[class_id] += 1

        if not valid_boxes:
            if kept:
                # Toàn bộ khung bao hỏng/trùng -> bỏ ảnh khỏi tập.
                n_invalid += 1
                continue
            n_empty += 1

        dst_img = images_out / src_img.name
        if dst_img.exists() or dst_img.is_symlink():
            dst_img.unlink()
        os.symlink(src_img.resolve(), dst_img)

        out_lines = valid_boxes
        (labels_out / f"{stem}.txt").write_text(
            "\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8"
        )
        n_images += 1
        n_boxes += len(out_lines)

    print(
        f"{dst_split.parent.name}/{dst_split.name}: images={n_images} boxes={n_boxes} "
        f"dropped_rickshaw_boxes={n_dropped} removed_only_rickshaw={skipped_only_rickshaw} "
        f"empty={n_empty} invalid={n_invalid} dup_removed={n_dup_removed} dup_kept={n_dup_kept}"
    )
    print("  " + ", ".join(f"{KEEP[i]}={counts[i]}" for i in range(len(KEEP))))
    audit = {
        "images": n_images,
        "boxes": n_boxes,
        "empty_labels": n_empty,
        "dropped_rickshaw_boxes": n_dropped,
        "removed_only_rickshaw_images": skipped_only_rickshaw,
        "invalid_boxes": n_invalid,
        "duplicate_boxes_removed": n_dup_removed,
        "duplicate_boxes_kept": n_dup_kept,
    }
    return n_images, n_boxes, n_dropped, skipped_only_rickshaw, counts, audit


def load_extra_manifest(
    manifest_path: Path,
    dst_train_images: Path,
    dst_train_labels: Path,
) -> tuple[int, int, Counter[int], list[dict], dict]:
    """Đọc tệp kê khai CSV bên ngoài, kiểm tra và ghi ảnh/nhãn vào tập huấn luyện."""
    base = manifest_path.parent
    grouped: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
    audit = Counter()
    records: list[dict] = []
    counts: Counter[int] = Counter()
    n_images = n_boxes = 0

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "image_path", "source_image_id", "source", "license",
            "annotation_version", "camera_session", "split", "class_name",
            "x1", "y1", "x2", "y2",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise SystemExit(f"Tệp kê khai thiếu cột: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            grouped.setdefault(row["image_path"], []).append(row)

    used_names: set[str] = set()
    for image_rel, rows in grouped.items():
        meta = rows[0]
        if meta["split"] != "train":
            raise SystemExit(f"Ảnh bổ sung chỉ được phép vào tập huấn luyện: {image_rel} split={meta['split']}")
        image_path = Path(image_rel)
        if not image_path.is_absolute():
            image_path = base / image_path
        if not image_path.is_file():
            raise SystemExit(f"Không tìm thấy ảnh bổ sung: {image_path}")
        if image_path.suffix.lower() not in IMAGE_EXTS:
            raise SystemExit(f"Định dạng ảnh bổ sung không hỗ trợ: {image_path}")

        with Image.open(image_path) as image:
            width, height = image.size
        boxes: list[tuple[int, float, float, float, float]] = []
        for row in rows:
            ext_name = row["class_name"]
            if ext_name not in EXTERNAL_CLASS_MAP:
                raise SystemExit(f"Nhãn bên ngoài chưa ánh xạ: {ext_name!r} ({image_rel})")
            target = EXTERNAL_CLASS_MAP[ext_name]
            class_id = CLASS_IDS[target]
            try:
                x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
            except ValueError:
                audit["invalid_boxes"] += 1
                continue
            if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
                audit["invalid_boxes"] += 1
                continue
            if x2 <= x1 or y2 <= y1:
                audit["invalid_boxes"] += 1
                continue
            status, x1, y1, x2, y2 = _clip_box(x1, y1, x2, y2, width, height)
            if status == "invalid":
                audit["invalid_boxes"] += 1
                continue
            if status == "clipped":
                audit["clipped_boxes"] += 1
            x = (x1 + x2) / 2 / width
            y = (y1 + y2) / 2 / height
            w = (x2 - x1) / width
            h = (y2 - y1) / height
            if w <= 0 or h <= 0:
                audit["invalid_boxes"] += 1
                continue
            boxes.append((class_id, x, y, w, h))

        if not boxes:
            audit["images_without_valid_boxes"] += 1
            continue

        source_slug = "".join(ch if ch.isalnum() else "_" for ch in meta["source"].lower())[:24]
        stem = f"extra_{source_slug}_{meta['source_image_id']}"
        candidate = stem
        counter = 1
        while candidate in used_names:
            counter += 1
            candidate = f"{stem}_{counter}"
        used_names.add(candidate)
        dst_img = dst_train_images / f"{candidate}{image_path.suffix.lower()}"
        os.symlink(image_path.resolve(), dst_img)
        lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]
        (dst_train_labels / f"{candidate}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts.update(c for c, *_ in boxes)
        n_images += 1
        n_boxes += len(boxes)
        records.append({
            "split": "train",
            "file": dst_img.name,
            "source": meta["source"],
            "source_image_id": meta["source_image_id"],
            "license": meta["license"],
            "annotation_version": meta["annotation_version"],
            "camera_session": meta["camera_session"],
            "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "width": width,
            "height": height,
            "boxes": len(boxes),
        })

    print(
        f"extra/train: images={n_images} boxes={n_boxes} "
        + ", ".join(f"{KEEP[i]}={counts[i]}" for i in range(len(KEEP)))
    )
    return n_images, n_boxes, counts, records, dict(audit)


def _clip_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int):
    """Cắt khung bao theo tọa độ điểm ảnh vào biên ảnh; nới dung sai 1 điểm ảnh, vượt quá coi là hỏng."""
    tol = 1.0
    if x1 < -tol or y1 < -tol or x2 > width + tol or y2 > height + tol:
        return "invalid", x1, y1, x2, y2
    cx1, cy1 = max(0.0, x1), max(0.0, y1)
    cx2, cy2 = min(float(width), x2), min(float(height), y2)
    status = "clipped" if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2) else "ok"
    return status, cx1, cy1, cx2, cy2


def verify_membership(src_root: Path, dst_root: Path) -> None:
    """Đảm bảo tập xác thực (valid) và tập kiểm thử (test) giữ nguyên danh sách ảnh so với nguồn gốc."""
    for split in ("valid", "test"):
        src_names = sorted(p.name for p in (src_root / split / "images").iterdir())
        dst_names = sorted(p.name for p in (dst_root / split / "images").iterdir())
        if src_names != dst_names:
            raise SystemExit(
                f"Split {split} thay đổi thành viên ảnh! "
                f"src={len(src_names)} dst={len(dst_names)}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="data/vehicle-detection")
    parser.add_argument("--dst", default="data/vehicle-detection-6c")
    parser.add_argument("--output", default=None, help="alias của --dst")
    parser.add_argument("--extra-manifest", type=Path, default=None,
                        help="Tệp CSV khung bao bên ngoài (điểm ảnh), chỉ trộn vào tập huấn luyện")
    parser.add_argument("--reference", type=Path, default=None,
                        help="Dataset 6 lớp gốc để đối chiếu thành viên valid/test")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.output or args.dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    audits: dict[str, dict] = {}
    class_counts: dict[str, dict] = {}
    split_sources: list[str] = []

    for name in ("train", "valid", "test"):
        # Tập huấn luyện của đợt dữ liệu v1 đã sạch khung bao trùng; tập xác thực/kiểm thử giữ nguyên vì dùng để đánh giá độc lập (holdout).
        result = convert_split(
            src / name,
            dst / SPLITS[name],
            SPLITS[name],
            dedupe_boxes=(name == "train"),
        )
        n_images, n_boxes, _dropped, _skipped, counts, audit = result
        audits[SPLITS[name]] = audit
        class_counts[SPLITS[name]] = {
            "images": n_images,
            "empty_labels": audit["empty_labels"],
            "boxes": n_boxes,
            "classes": {KEEP[i]: counts[i] for i in range(len(KEEP))},
        }

    extras: list[dict] = []
    extra_audit: dict = {}
    if args.extra_manifest is not None:
        manifest = args.extra_manifest
        if not manifest.is_file():
            raise SystemExit(f"Không tìm thấy tệp kê khai bổ sung: {manifest}")
        n_images, n_boxes, counts, records, extra_audit = load_extra_manifest(
            manifest, dst / "train" / "images", dst / "train" / "labels"
        )
        extras.extend(records)
        split_sources.append(str(manifest))
        class_counts["train"]["images"] += n_images
        class_counts["train"]["boxes"] += n_boxes
        for index, name in enumerate(KEEP):
            class_counts["train"]["classes"][name] += counts[index]
        audits["train"]["extra_images"] = n_images
        audits["train"]["extra_boxes"] = n_boxes
        audits["train"]["extra_audit"] = extra_audit

    reference = args.reference or (Path("data/vehicle-detection-6c") if dst.name != "vehicle-detection-6c" else None)
    if reference is not None and reference.is_dir() and reference.resolve() != dst.resolve():
        verify_membership(reference, dst)

    data_yaml = (
        f"path: {dst.resolve()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        f"nc: {len(KEEP)}\n"
        f"names: {KEEP}\n"
    )
    (dst / "data.yaml").write_text(data_yaml, encoding="utf-8")

    manifest_payload = {
        "dataset": dst.name,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "class_names": KEEP,
        "splits": {
            split: {
                "images": class_counts[split]["images"],
                "boxes": class_counts[split]["boxes"],
                "empty_labels": class_counts[split]["empty_labels"],
                "classes": class_counts[split]["classes"],
            }
            for split in ("train", "valid", "test")
        },
        "sources": [
            {**ORIGINAL_SOURCE, "splits": ["train", "valid", "test"]},
            *(
                [
                    {
                        "name": extras[0]["source"],
                        "license": extras[0]["license"],
                        "annotation_version": extras[0]["annotation_version"],
                        "manifest": split_sources[0],
                        "splits": ["train"],
                        "images": len(extras),
                    }
                ]
                if extras
                else []
            ),
        ],
        "extras": extras,
        "label_audit": audits,
        "notes": [
            "Split gốc Kaggle giữ nguyên; valid/test không đổi thành viên ảnh.",
            "Box trùng hệt nhau chỉ bỏ ở train; duplicate ở test được giữ nguyên để không đổi benchmark cũ.",
            "Extra chỉ thêm vào train; valid/test không bao giờ trộn external.",
        ],
    }
    (dst / "dataset_manifest.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (dst / "class_counts.json").write_text(
        json.dumps(class_counts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Đã ghi {dst / 'data.yaml'}")
    print(f"Đã ghi {dst / 'dataset_manifest.json'}")
    print(f"Đã ghi {dst / 'class_counts.json'}")


if __name__ == "__main__":
    main()
