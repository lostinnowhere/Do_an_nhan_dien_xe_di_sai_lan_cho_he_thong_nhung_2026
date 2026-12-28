"""Tạo cách chia tập T2 tách biệt theo nội dung ảnh, không sửa dữ liệu hay bộ nhớ đệm cũ."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import yaml

CLASSES = ["bicycle", "bus", "car", "motorbike", "truck", "van"]


def prepare(src: Path, dst: Path, calibration_count: int) -> dict:
    config = yaml.safe_load((src / "data.yaml").read_text())
    if config["names"] != CLASSES:
        raise ValueError("Sai thứ tự 6 lớp")
    dst.mkdir(parents=True, exist_ok=False)
    data = {}
    for split in ("train", "valid", "test"):
        images = sorted((src / split / "images").iterdir())
        data[split] = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in images}
        if not images:
            raise ValueError(f"Tập rỗng: {split}")
    # ft1 đã học trên tập huấn luyện cũ. Cần loại ảnh trùng khỏi cả tập xác thực dùng để đánh giá ft1.
    test = set(data["test"].values())
    overlap = set(data["train"].values()) & set(data["valid"].values())
    audit = {"source": src.name, "overlap_train_valid": sorted(overlap),
             "overlap_train_test": len(test.intersection(data["train"].values())),
             "splits": {}, "excluded": []}
    train = []
    for split in ("train", "valid"):
        images = dst / split / "images"
        labels = dst / split / "labels"
        images.mkdir(parents=True)
        labels.mkdir()
        seen = set()
        counts = Counter()
        for path, digest in data[split].items():
            if digest in test or digest in overlap or digest in seen:
                audit["excluded"].append({"file": str(path.relative_to(src)), "sha256": digest,
                                          "reason": "test" if digest in test else
                                          "train_valid" if digest in overlap else "duplicate"})
                continue
            label = src / split / "labels" / (path.stem + ".txt")
            ids = [int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()]
            counts.update(ids)
            seen.add(digest)
            (images / path.name).symlink_to(path.resolve())
            (labels / label.name).symlink_to(label.resolve())
            if split == "train":
                train.append((path.name, set(ids)))
        audit["splits"][split] = {"images": len(seen), "boxes": sum(counts.values()),
                                  "classes": {c: counts[i] for i, c in enumerate(CLASSES)},
                                  "sha256_sorted_hashes": hashlib.sha256(
                                      "".join(sorted(seen)).encode()).hexdigest()}
    # Mẫu tái lập, ưu tiên đủ lớp ít gặp rồi lấy ngẫu nhiên cả ảnh nền.
    rng = random.Random(42)
    rng.shuffle(train)
    selected = set()
    for cid in (4, 5, 0, 3, 1, 2):
        bucket = [name for name, ids in train if cid in ids and name not in selected]
        selected.update(bucket[:calibration_count // 10])
    rest = [name for name, _ in train if name not in selected]
    selected.update(rest[:calibration_count - len(selected)])
    if len(selected) != calibration_count or not selected:
        raise ValueError("Số ảnh hiệu chuẩn ngoài phạm vi tập huấn luyện")
    (dst / "calibration.txt").write_text("".join(f"{name}\n" for name in sorted(selected)))
    audit["calibration_count"] = len(selected)
    (dst / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (dst / "data.yaml").write_text(yaml.safe_dump({
        "path": str(dst.resolve()), "train": "train/images", "val": "valid/images",
        "nc": len(CLASSES), "names": CLASSES,
    }))
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("data/vehicle-detection-6c-v2"))
    parser.add_argument("--dst", type=Path, default=Path("data/vehicle-detection-6c-t2"))
    parser.add_argument("--calibration-count", type=int, default=320)
    args = parser.parse_args()
    print(prepare(args.src, args.dst, args.calibration_count)["splits"])
