"""Đo vùng quan tâm (ROI) trên cùng khung hình, gồm cả thời gian xuất bằng chứng. Chạy python -m scripts.benchmark_roi."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import cv2
import onnxruntime
import pandas as pd
import ultralytics

from webapp.inference import Tracker
from webapp.pipeline import (
    _save_clips,
    assign_lane_names,
    confirm_violations,
    load_lanes,
)

VIDEO = Path("samples/20221003-115037.mp4")
LANES = Path("samples/lanes.json")
SHAPES = {
    "full640": (640, None), "crop640": (640, .05), "crop416": (416, .05),
    "crop384x352": ((384, 352), .05), "crop384x320": ((384, 320), .05),
    "crop416x352": ((416, 352), .05), "wide384x320": ((384, 320), .10),
}


def weights(size):
    if isinstance(size, int):
        return Path(f"models/yolo11n_6c_ft_int8_{size}.onnx")
    return Path(f"runs/t2_exp/roi/ft1_int8_{size[0]}x{size[1]}.onnx")


def run(name, destination, limit):
    lanes = load_lanes(LANES)
    hw, margin = SHAPES[name]
    destination.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    tracker = Tracker(weights(hw), "cpu", .25, hw, lanes, margin)
    cap = cv2.VideoCapture(str(VIDEO))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows, stages = [], []
    try:
        for i in range(1, min(count, limit or count) + 1):
            begin = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Thiếu khung hình {i}")
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            decoded = time.perf_counter()
            observations, times = tracker(frame, i, 0, pts)
            rows.extend(observations)
            end = time.perf_counter()
            stages.append({**times, "decode": 1000 * (decoded - begin), "frame": 1000 * (end - begin)})
            if i == 20:
                warm = end
    finally:
        cap.release()
    rules = time.perf_counter()
    table = pd.DataFrame(rows, columns=None if rows else
                         ["frame", "track_id", "class_name", "bottom_x", "bottom_y"])
    assigned = assign_lane_names(table, lanes)
    full = confirm_violations(assigned, 10, {l["name"]: l.get("allowed_classes") for l in lanes},
                              frame_height=height)
    detail = full[full["confirmed_violation"]]
    export = time.perf_counter()
    clips = _save_clips(VIDEO, detail, lanes, destination, fps)
    done = time.perf_counter()
    full.to_csv(destination / "tracks.csv", index=False)
    steady = pd.DataFrame(stages[20:])
    return {
        "name": name, "path": str(destination), **tracker.info,
        "frame_range": [1, len(stages)], "warmup_frames": 20, "startup_warmup_s": warm - started,
        "stage_mean_ms": steady.mean().to_dict(), "frame_p50_ms": steady.frame.median(),
        "frame_p95_ms": steady.frame.quantile(.95), "track_fps": len(steady) / (end - warm),
        "rules_s": export - rules, "clips_s": done - export, "total_s": done - started,
        "e2e_fps": len(stages) / (done - started), "events": clips,
        "tracks_inside": int(full[full.lane_name != "unknown"].track_id.nunique()),
        "peak_rss_kib_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cases", nargs="+", choices=SHAPES, default=list(SHAPES))
    args = parser.parse_args()
    if args.limit and args.limit <= 20:
        parser.error("Cần hơn 20 khung hình khởi động")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "python": platform.python_version(), "opencv": cv2.__version__,
            "ultralytics": ultralytics.__version__, "ort": onnxruntime.__version__,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (VIDEO, LANES, Path(__file__), Path("webapp/inference.py"))}}
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (args.out / "measurements.jsonl").open("x") as output:
        for rep in range(1, args.reps + 1):
            for name in (args.cases if rep % 2 else reversed(args.cases)):
                item = run(name, args.out / f"{name}_{rep}", args.limit)
                print(json.dumps({"rep": rep, **item}, ensure_ascii=False), file=output, flush=True)
                print(rep, name, item["track_fps"], item["e2e_fps"], len(item["events"]), flush=True)
