#!/usr/bin/env bash
# Hai nhánh cùng bắt đầu từ ft1, chỉ E bật mô phỏng lượng tử hóa. Luôn giữ cả tệp trọng số tốt nhất (best) và tệp cuối (last).
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-.venv/bin/python}"
dir="${T2_DIR:-runs/t2_exp}"
mkdir -p "$dir"
for run in D E; do
    if [[ -e "$dir/$run" || -e "$dir/$run.log" ]]; then
        echo "Đã có $run, đặt T2_DIR mới để giữ nguyên thí nghiệm." >&2
        exit 1
    fi
    extra=()
    if [[ $run = E ]]; then extra+=(--qat-int8); fi
    "$py" scripts/train_yolo11n.py --model models/yolo11n_6c_ft.pt \
        --data data/vehicle-detection-6c-t2/data.yaml --project "$dir" --name "$run" \
        --epochs 5 --batch 16 --imgsz 640 --workers 4 --device 0 --seed 42 \
        --optimizer AdamW --lr0 0.00005 --lrf 0.1 --cos-lr --warmup-epochs 0.5 \
        --warmup-bias-lr 0.00005 --mosaic 0 --close-mosaic 0 --mixup 0 \
        --degrees 0 --fliplr 0.5 --flipud 0 "${extra[@]}" > "$dir/$run.log" 2>&1
    tail -n 2 "$dir/$run.log"
    "$py" scripts/export_onnx.py --weights "$dir/$run/weights/best.pt" \
        --output "$dir/$run/fp32_640.onnx" >> "$dir/$run.log" 2>&1
    "$py" scripts/quantize_onnx.py --input "$dir/$run/fp32_640.onnx" \
        --output "$dir/$run/int8_640.onnx" >> "$dir/$run.log" 2>&1
done
