#!/usr/bin/env python3
"""Chọn ảnh MIO-TCD Localization (xe tải, xe van, xe máy) thành tệp kê khai phụ.

Nguồn: MIO-TCD Localization (CC BY-NC-SA 4.0), nhãn gt_train.csv và ảnh trong
MIO-TCD-Localization.tar. Script lọc ảnh chỉ chứa các lớp ánh xạ an toàn sang 6
lớp xe của dự án, chọn mẫu phân tầng theo lớp yếu, khử gần trùng bằng băm ảnh
sai khác (dHash) và ghi tệp kê khai CSV để `scripts/prepare_dataset.py
--extra-manifest` trộn vào tập huấn luyện.

Cách dùng:
    python scripts/import_mio_tcd.py \
        --csv /tmp/opencode/MIO-TCD-Localization-Code/gt_train.csv \
        --archive /run/media/hoang/HDD-512GB/mio-loc.tar \
        --out data/mio-tcd-extra
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "MIO-TCD Localization"
LICENSE = "CC BY-NC-SA 4.0"
ANNOTATION_VERSION = "gt_train-2016"

# Nhãn nguồn -> lớp xe của dự án. pickup_truck, motorized_vehicle,
# non-motorized_vehicle, pedestrian không được ánh xạ tự động (loại cả ảnh).
CLASS_MAP = {
    "bicycle": "bicycle",
    "bus": "bus",
    "car": "car",
    "motorcycle": "motorbike",
    "articulated_truck": "truck",
    "single_unit_truck": "truck",
    "work_van": "van",
}


def read_boxes(csv_path: Path) -> dict[str, list[tuple[str, int, int, int, int]]]:
    boxes: dict[str, list[tuple[str, int, int, int, int]]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) != 6:
                continue
            image_id, name, x1, y1, x2, y2 = row
            boxes[image_id].append((name, int(x1), int(y1), int(x2), int(y2)))
    return boxes


def dhash(image: Image.Image, size: int = 8) -> int:
    gray = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = gray.tobytes()
    bits = 0
    for row in range(size):
        offset = row * (size + 1)
        for col in range(size):
            bits = (bits << 1) | (pixels[offset + col] > pixels[offset + col + 1])
    return bits


def hash_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def select_images(
    boxes: dict[str, list[tuple[str, int, int, int, int]]],
    seed: int,
    quotas: dict[str, int],
) -> tuple[list[str], dict[str, list[str]]]:
    clean: dict[str, list[tuple[str, int, int, int, int]]] = {}
    excluded = Counter()
    for image_id, items in boxes.items():
        unknown = sorted({name for name, *_ in items if name not in CLASS_MAP})
        if unknown:
            excluded.update(unknown)
            continue
        clean[image_id] = items

    ids = sorted(clean)
    buckets = {
        "van": [i for i in ids if any(name == "work_van" for name, *_ in clean[i])],
        "truck": [
            i
            for i in ids
            if any(name in ("articulated_truck", "single_unit_truck") for name, *_ in clean[i])
        ],
        "motorbike": [i for i in ids if any(name == "motorcycle" for name, *_ in clean[i])],
    }
    rng = random.Random(seed)
    selected: list[str] = []
    chosen: set[str] = set()
    chosen_by_bucket: dict[str, list[str]] = {}
    for bucket, quota in quotas.items():
        candidates = [i for i in buckets[bucket] if i not in chosen]
        pick = rng.sample(candidates, min(quota, len(candidates)))
        chosen_by_bucket[bucket] = pick
        selected.extend(pick)
        chosen.update(pick)
    return sorted(selected), chosen_by_bucket


def extract_images(archive: Path, selected: set[str], out_images: Path) -> dict[str, Path]:
    out_images.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    with tarfile.open(archive, mode="r|") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = member.name.split("/")
            if len(parts) < 3 or parts[-2] != "train":
                continue
            stem = Path(parts[-1]).stem
            if stem not in selected:
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            target = out_images / f"mio_{stem}{Path(parts[-1]).suffix.lower()}"
            target.write_bytes(extracted.read())
            found[stem] = target
    missing = sorted(selected - set(found))
    if missing:
        raise SystemExit(f"Thiếu {len(missing)} ảnh trong tệp nén, ví dụ {missing[:5]}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Tạo tệp kê khai phụ MIO-TCD cho dự án")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data/mio-tcd-extra")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--van", type=int, default=350)
    parser.add_argument("--truck", type=int, default=400)
    parser.add_argument("--motorbike", type=int, default=150)
    parser.add_argument("--max-hamming", type=int, default=5,
                        help="loại ảnh có khoảng cách dHash tới ảnh đã giữ ≤ ngưỡng này")
    parser.add_argument("--max-images", type=int, default=900,
                        help="giới hạn số ảnh giữ lại sau khử trùng (0 = không giới hạn)")
    args = parser.parse_args()

    boxes = read_boxes(args.csv)
    selected, _ = select_images(
        boxes, args.seed, {"van": args.van, "truck": args.truck, "motorbike": args.motorbike}
    )
    images_dir = args.out / "images"
    if images_dir.exists():
        for old in images_dir.iterdir():
            if old.is_file():
                old.unlink()
    extracted = extract_images(args.archive, set(selected), images_dir)

    kept: list[str] = []
    hashes: list[tuple[str, int]] = []
    dropped_dups: list[dict[str, str]] = []
    seen_sha: dict[str, str] = {}
    rejected_boxes = 0
    rows: list[dict[str, str | int]] = []

    for image_id in selected:
        path = extracted[image_id]
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in seen_sha:
            path.unlink()
            dropped_dups.append({"image": image_id, "duplicate_of": seen_sha[sha], "reason": "sha256"})
            continue
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            phash = dhash(image)
        dup_of = next((other for other, other_hash in hashes if hash_distance(phash, other_hash) <= args.max_hamming), None)
        if dup_of is not None:
            path.unlink()
            dropped_dups.append({"image": image_id, "duplicate_of": dup_of, "reason": "dhash"})
            continue
        image_boxes = []
        for name, x1, y1, x2, y2 in boxes[image_id]:
            x1c, y1c = max(0, min(width, x1)), max(0, min(height, y1))
            x2c, y2c = max(0, min(width, x2)), max(0, min(height, y2))
            if x2c <= x1c or y2c <= y1c:
                rejected_boxes += 1
                continue
            image_boxes.append((CLASS_MAP[name], x1c, y1c, x2c, y2c))
        if not image_boxes:
            path.unlink()
            continue
        seen_sha[sha] = image_id
        hashes.append((image_id, phash))
        kept.append(image_id)
        for class_name, x1c, y1c, x2c, y2c in image_boxes:
            rows.append({
                "image_path": f"images/{path.name}",
                "source_image_id": image_id,
                "source": SOURCE,
                "license": LICENSE,
                "annotation_version": ANNOTATION_VERSION,
                "camera_session": "mio-tcd-train",
                "split": "train",
                "class_name": class_name,
                "x1": x1c,
                "y1": y1c,
                "x2": x2c,
                "y2": y2c,
            })

    if args.max_images and len(kept) > args.max_images:
        rng = random.Random(args.seed)
        keep_set = set(rng.sample(kept, args.max_images))
        for image_id in kept:
            if image_id not in keep_set:
                extracted[image_id].unlink()
        kept = [image_id for image_id in kept if image_id in keep_set]
        rows = [row for row in rows if row["source_image_id"] in keep_set]

    manifest = args.out / "manifest.csv"
    fields = [
        "image_path", "source_image_id", "source", "license", "annotation_version",
        "camera_session", "split", "class_name", "x1", "y1", "x2", "y2",
    ]
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    class_counts = Counter(str(row["class_name"]) for row in rows)
    report = {
        "source": SOURCE,
        "license": LICENSE,
        "annotation_version": ANNOTATION_VERSION,
        "seed": args.seed,
        "selected_before_dedupe": len(selected),
        "images_kept": len(kept),
        "boxes_kept": len(rows),
        "class_counts": dict(sorted(class_counts.items())),
        "dropped_near_duplicates": dropped_dups,
        "rejected_invalid_boxes": rejected_boxes,
        "manifest": str(manifest),
    }
    (args.out / "selection_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Giữ {len(kept)}/{len(selected)} ảnh, {len(rows)} khung bao, "
        f"loại {len(dropped_dups)} gần trùng: {dict(sorted(class_counts.items()))}"
    )
    print(f"Tệp kê khai: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
