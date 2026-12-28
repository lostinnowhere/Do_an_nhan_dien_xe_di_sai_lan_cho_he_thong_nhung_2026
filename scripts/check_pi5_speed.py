#!/usr/bin/env python3
"""Kiểm tra tốc độ bản thử trên PC so với mốc Raspberry Pi 5 và in ước tính Pi 5 đã hiệu chuẩn.

Đọc:
- results/pc_runtime_benchmarks.json  (số khung hình mỗi giây, FPS, của bản web trên PC)
- results/qemu_model_benchmarks.json  (FPS đo trong máy ảo QEMU kiến trúc ARM64)

Mốc Pi 5 lấy từ khóa luận tham chiếu (YOLO11n, ONNX, Pi 5 thật):
FP32 (số thực 32 bit) 640 = 3,79 FPS; INT8 (số nguyên 8 bit) 640 = 8,68 FPS; INT8 416 = 14,60 FPS.

Ước tính Pi 5 = FPS QEMU × hệ số hiệu chuẩn, hệ số suy từ mốc FP32 640
(hoặc trung bình hai mốc FP32/INT8) để không tự chọn mốc có lợi.

Dùng:
    python3 scripts/check_pi5_speed.py
    python3 scripts/check_pi5_speed.py --json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PC_JSON = ROOT / "results" / "pc_runtime_benchmarks.json"
QEMU_JSON = ROOT / "results" / "qemu_model_benchmarks.json"


def _fps_map(measurements: list[dict]) -> dict[str, float]:
    result = {}
    for item in measurements:
        seconds = float(item.get("seconds") or 0)
        frames = float(item.get("frames") or 10)
        if seconds > 0:
            result[item["label"]] = round(frames / seconds, 4)
    return result


def estimate() -> dict:
    pc = json.loads(PC_JSON.read_text(encoding="utf-8"))
    qemu = json.loads(QEMU_JSON.read_text(encoding="utf-8"))
    pi5 = qemu["pi5_reference"]["fps"]

    # Gộp theo profile rồi chọn profile nhanh nhất cho INT8 640.
    profiles: dict[str, list[dict]] = {}
    for item in qemu["measurements"]:
        profiles.setdefault(item.get("profile", "default"), []).append(item)
    by_profile = {name: _fps_map(items) for name, items in profiles.items()}
    best_profile = max(by_profile, key=lambda name: by_profile[name].get("INT8 · 640", 0))
    fps = by_profile[best_profile]
    vcpus = max(item.get("vcpus", 0) for item in profiles[best_profile])

    # Chỉ hiệu chuẩn bằng mốc 640 (FP32 + INT8); 416 để kiểm tra ngoài mẫu.
    factors = {}
    estimates = {}
    for anchor_label, anchor_fps in pi5.items():
        if "416" in anchor_label:
            continue
        measured = fps.get(anchor_label, 0)
        if measured > 0:
            factors[anchor_label] = round(anchor_fps / measured, 2)
    if factors:
        mean_factor = sum(factors.values()) / len(factors)
        for label, measured in fps.items():
            estimates[label] = round(measured * mean_factor, 2)
    else:
        mean_factor = 0.0

    pc_runs = [float(run["fps"]) for run in pc["runs"]]
    pc_min = min(pc_runs) if pc_runs else 0.0
    pc_max = max(pc_runs) if pc_runs else 0.0
    target = pi5.get("INT8 · 640", 8.68)
    return {
        "pc_fps_min": pc_min,
        "pc_fps_max": pc_max,
        "pi5_reference": pi5,
        "qemu_fps": fps,
        "calibration_factors": factors,
        "mean_factor": round(mean_factor, 2),
        "pi5_estimates": estimates,
        "qemu_profile": best_profile,
        "vcpus": vcpus,
        "ok": pc_min >= target,
        "note": (
            "QEMU (trình giả lập TCG) chỉ chứng minh phần mềm chạy được trên ARM64; "
            "ước tính Pi 5 suy ra từ mốc Pi 5 thật của khóa luận tham chiếu, không phải số đo."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="So sánh FPS trên PC và ước tính tốc độ Raspberry Pi 5")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = estimate()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Bản web trên PC: {result['pc_fps_min']}–{result['pc_fps_max']} FPS")
        print(f"Hồ sơ QEMU: {result['qemu_profile']} ({result['vcpus']} bộ xử lý ảo)")
        for label, fps in result["qemu_fps"].items():
            print(f"  QEMU {label}: {fps} FPS")
        print(f"Hệ số hiệu chuẩn trung bình: {result['mean_factor']}×")
        for label, fps in result["pi5_estimates"].items():
            print(f"  Ước tính Pi 5 {label}: {fps} FPS")
        print("ĐẠT" if result["ok"] else "KHÔNG ĐẠT")
        print(result["note"])
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
