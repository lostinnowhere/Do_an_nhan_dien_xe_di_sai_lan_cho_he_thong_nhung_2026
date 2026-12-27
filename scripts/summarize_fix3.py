"""Tổng hợp phép đo đã hoàn tất vào results/fix3; không chạy suy luận."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import pandas as pd

from scripts.score_roi import score

ROOT = Path("results/fix3")
MODELS = ("base_int8", "ft1_fp32", "ft1_int8", "ft1_static17", "ft1_mixed",
          "D_fp32", "D_int8", "E_fp32", "E_int8")
CAPTURES = ("recorded_hls_paced", "camera_hls", "demo_paced_roi")


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def validations():
    rows = []
    for name in MODELS:
        entry = read(ROOT / "val" / f"{name}.json")
        assert entry["split"] == "val" and entry["tensor"] == [1, 3, 640, 640]
        assert entry["op_metrics"]["tp"] + entry["op_metrics"]["fn"] == 3027
        rows.append({
            "run": name, "mAP50": entry["mAP50"], "mAP50-95": entry["mAP50-95"],
            "F1@0.25": entry["op_metrics"]["f1"], "MAPE@0.25": entry["count_mape"]["mape"],
            "truck AP50-95": entry["per_class"]["truck"]["mAP50-95"],
            "van AP50-95": entry["per_class"]["van"]["mAP50-95"],
            "motorbike AP50-95": entry["per_class"]["motorbike"]["mAP50-95"],
            "MB": round(entry["bytes"] / 1e6, 2),
        })
    return rows


def benchmarks():
    probes = pd.read_csv(ROOT / "roi_probe_points.csv")
    cases = defaultdict(list)
    scores, raw = {}, []
    for path in (Path("runs/t2_exp/paired"), Path("runs/t2_exp/paired_repeat")):
        for line in (path / "measurements.jsonl").read_text().splitlines():
            item = json.loads(line)
            assert item["frame_range"] == [1, 736] and item["threads"] == 4
            cases[item["name"]].append(item)
            scores[item["path"]] = score(probes, pd.read_csv(Path(item["path"]) / "tracks.csv"))
            raw.append(item)
    rows = []
    for name, items in cases.items():
        if len(items) != 3:
            raise ValueError(f"{name}: cần 3 phép đo, hiện có {len(items)}")
        matched = [scores[item["path"]] for item in items]
        rows.append({
            "case": name, "tensor H×W": "×".join(str(v) for v in items[0]["tensor"][2:]),
            "infer ms": round(median(item["stage_mean_ms"]["inference"] for item in items), 2),
            "frame p95 ms": round(median(item["frame_p95_ms"] for item in items), 2),
            "track FPS": round(median(item["track_fps"] for item in items), 2),
            "e2e FPS": round(median(item["e2e_fps"] for item in items), 2),
            "hits/27": median(s["hits"] for s in matched),
            "ID changes": median(s["sampled_id_changes"] for s in matched),
            "clips": median(len(item["events"]) for item in items),
        })
    return rows, scores, raw


def live():
    rows = []
    for name in CAPTURES:
        entry = read(ROOT / f"{name}_metrics.json")
        rows.append({
            "source": name, "seconds": round(entry["elapsed_sec"], 2),
            "decoded FPS": round(entry["decoded_fps"], 2), "processed FPS": round(entry["processed_fps"], 2),
            "coverage %": round(100 * entry["processed_total"] / entry["decoded_total"], 2),
            "queue p95 ms": round(entry["queue_age_p95_ms"], 2),
            "inference gaps": entry["dropped_inference_total"],
            "evidence drops": entry["dropped_evidence_total"], "clips": entry["clips"],
        })
    return rows


def markdown(rows):
    headers = list(rows[0])
    lines = [headers, ["---"] + ["---:"] * (len(headers) - 1)]
    lines.extend(list(r.values()) for r in rows)
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


if __name__ == "__main__":
    val = validations()
    roi, points, measurements = benchmarks()
    streams = live()
    for name, rows in (("validation", val), ("roi", roi), ("live", streams)):
        write_csv(ROOT / f"{name}_comparison.csv", rows)
    (ROOT / "roi_points_scores.json").write_text(json.dumps(points, indent=2) + "\n")
    (ROOT / "roi_measurements.json").write_text(json.dumps(measurements, indent=2) + "\n")
    (ROOT / "comparison.md").write_text(
        "# LaneGuard Fix3 — kết quả trước/sau\n\n"
        "Phương pháp, dữ liệu và giới hạn: [nhật ký Fix3](README.md).\n\n"
        "## Fine-tune và INT8: validation 1053 ảnh\n\n" + markdown(val)
        + "\n\n## ROI: median 3 lần đo trên cùng 736 frame\n\n" + markdown(roi)
        + "\n\n`hits/27` là số điểm xe gán đúng lớp có track trong làn; "
        "không phải AP hoặc điểm F1 vi phạm. Số clip là đầu ra của hệ thống.\n\n"
        "## Livestream và phát lại theo PTS\n\n" + markdown(streams) + "\n"
    )
