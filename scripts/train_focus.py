"""Fine-tune YOLO11n on a reproducible subset of the deduplicated train split."""

import argparse
import random
from pathlib import Path

import yaml


def main():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["F", "G", "H", "I"])
    run = parser.parse_args().run
    root = Path("data/vehicle-detection-6c-t2").resolve()
    project = Path("runs/t3").resolve()
    config = yaml.safe_load((root / "data.yaml").read_text())
    if config["names"] != ["bicycle", "bus", "car", "motorbike", "truck", "van"]:
        parser.error("Sai thứ tự sáu lớp xe")
    if (project / run).exists():
        parser.error(f"Đã có thư mục {project / run}; giữ nguyên lần chạy trước")
    project.mkdir(parents=True, exist_ok=True)
    extra = run in {"G", "I"}
    focus, other = [], []
    for image in sorted((root / "train/images").glob("*.jpg")):
        if not extra and not (Path("data/vehicle-detection-6c/train/images") / image.name).exists():
            continue
        label = root / "train/labels" / image.with_suffix(".txt").name
        ids = {line.split()[0] for line in label.read_text().splitlines() if line.strip()}
        (focus if ids & {"4", "5"} else other).append(str(image))
    expected = 8401 if extra else 7501
    if len(focus) + len(other) != expected or not 0 < len(focus) <= len(other):
        parser.error(f"Kiểm tra tập T2: cần {expected} ảnh trước khi lấy mẫu")
    train = project / f"{run}.txt"
    train.write_text("\n".join(focus + random.Random(42).sample(other, len(focus))) + "\n")
    config["train"] = str(train)
    data = project / f"{run}.yaml"
    data.write_text(yaml.safe_dump(config))
    fast = run in {"H", "I"}
    YOLO("models/yolo11n_6c_ft.pt").train(
        data=str(data), project=str(project), name=run, epochs=10 if run == "H" else 5,
        batch=48 if fast else 16, imgsz=640, workers=8 if run == "H" else 4,
        cache="ram" if run == "H" else False, amp=True, deterministic=not fast,
        device="0", seed=42, optimizer="AdamW", lr0=0.00015, lrf=0.1,
        cos_lr=True, warmup_epochs=0.5, warmup_bias_lr=0.00015, mosaic=0.0,
        close_mosaic=0, mixup=0.0, freeze=10, plots=False,
    )


if __name__ == "__main__":
    main()
