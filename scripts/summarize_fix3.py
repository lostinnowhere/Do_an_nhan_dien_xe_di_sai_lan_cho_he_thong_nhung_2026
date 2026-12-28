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
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator="\n")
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


def fresh_roi():
    """Số liệu ROI FP32 mới dùng cho phần trình bày; không thay đổi tệp CSV lịch sử."""
    probes = pd.read_csv(ROOT / "roi_probe_points.csv")
    run = Path("runs/roi_fp32_report")
    cases = defaultdict(list)
    for line in (run / "measurements.jsonl").read_text().splitlines():
        item = json.loads(line)
        assert item["frame_range"] == [1, 736] and item["warmup_frames"] == 20
        assert item["threads"] == 4 and item["device"] == "cpu"
        assert item["backend"] == "onnx" and item["conv_integer"] == 0 and item["qdq"] == 0
        matched = score(probes, pd.read_csv(Path(item["path"]) / "tracks.csv"))
        assert matched == item["score"]
        cases[item["name"]].append((item, matched))
    rows = []
    for name, pairs in cases.items():
        if len(pairs) != 3:
            raise ValueError(f"{name}: cần 3 phép đo, hiện có {len(pairs)}")
        items = [item for item, _ in pairs]
        matched = [result for _, result in pairs]
        rows.append({
            "Cấu hình": name,
            "Kích thước đầu vào (cao × rộng)": "×".join(str(v) for v in items[0]["tensor"][2:]),
            "Thời gian suy luận (ms)": round(median(item["stage_mean_ms"]["inference"] for item in items), 2),
            "Phân vị 95 thời gian mỗi khung hình (ms)": round(median(item["frame_p95_ms"] for item in items), 2),
            "Tốc độ theo dõi (khung hình/giây)": round(median(item["track_fps"] for item in items), 2),
            "Tốc độ toàn quy trình (khung hình/giây)": round(median(item["e2e_fps"] for item in items), 2),
            "Số vị trí xe khớp (trong 27)": int(median(result["hits"] for result in matched)),
            "Số lần đổi mã theo dõi": int(median(result["sampled_id_changes"] for result in matched)),
            "Số đoạn video": int(median(len(item["events"]) for item in items)),
        })
    return rows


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


def markdown(headers, rows):
    lines = [headers, ["---"] + ["---:"] * (len(headers) - 1)]
    lines.extend(list(row) for row in rows)
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def presentation(val, roi, streams):
    shown = {row["run"]: row for row in val}
    assert set(shown) == set(MODELS)
    val_rows = []
    for name in ("ft1_fp32", "D_fp32"):
        row = shown[name]
        val_rows.append([
            name, row["mAP50"], row["mAP50-95"], row["F1@0.25"], row["MAPE@0.25"],
            row["truck AP50-95"], row["van AP50-95"], row["motorbike AP50-95"], row["MB"],
        ])
    val_headers = [
        "Mô hình", "mAP50", "mAP50–95", "F1 tại ngưỡng 0,25", "MAPE tại ngưỡng 0,25",
        "AP50–95 xe tải", "AP50–95 xe van", "AP50–95 xe máy", "Kích thước tệp (MB)",
    ]
    roi_headers = list(roi[0])
    roi_rows = [list(row.values()) for row in roi]
    live_map = {
        "source": "Nguồn",
        "seconds": "Thời gian đo (giây)",
        "decoded FPS": "Tốc độ giải mã (khung hình/giây)",
        "processed FPS": "Tốc độ xử lý (khung hình/giây)",
        "coverage %": "Tỷ lệ xử lý (%)",
        "queue p95 ms": "Thời gian chờ trong hàng đợi, phân vị 95 (ms)",
        "inference gaps": "Số khung hình bị bỏ qua khi suy luận",
        "evidence drops": "Số lượt lưu ảnh bằng chứng bị loại",
        "clips": "Số đoạn video",
    }
    live_headers = [live_map[key] for key in streams[0]]
    live_rows = [list(row.values()) for row in streams]
    return (
        "# Kết quả đối chiếu thí nghiệm\n\n"
        "Phương pháp, dữ liệu và giới hạn: [nhật ký thí nghiệm](README.md).\n\n"
        "Phần so sánh mô hình chỉ dùng hai lần đánh giá định dạng số thực dấu phẩy động 32 bit (FP32) "
        "trên tập xác thực đã lọc ảnh trùng; các lượt thử lượng tử hóa được giữ trong tệp dữ liệu gốc "
        "nhưng không dùng để trình bày. `ft1` là mô hình sau lần tinh chỉnh thứ nhất và đang được chọn; "
        "`D` là phương án tinh chỉnh thêm năm vòng từ `ft1`. `mAP50` và `mAP50–95` là độ chính xác "
        "trung bình theo lớp tại ngưỡng trùng khớp khung bao 0,50 và trung bình qua các ngưỡng từ 0,50 "
        "đến 0,95. `F1` là trung bình điều hòa của tỷ lệ dự đoán đúng và tỷ lệ xe được phát hiện; "
        "`MAPE` là sai số phần trăm tuyệt đối trung bình khi đếm từng loại xe. Các mô hình chạy bằng "
        "ONNX Runtime trên bộ xử lý trung tâm (CPU), mỗi lần một ảnh 640 × 640.\n\n"
        "## Đánh giá trên tập xác thực đã lọc trùng\n\n"
        + markdown(val_headers, val_rows)
        + "\n\nHai mô hình cùng đạt mAP50–95 là 0,4184 và F1 là 0,7591 khi làm tròn bốn chữ số thập phân. "
          "`ft1` có sai số đếm thấp hơn (`D` đạt MAPE 5,55% so với 5,11%).\n\n"
        "## Tốc độ xử lý theo vùng ảnh (ROI) trên mô hình `ft1` FP32\n\n"
        "Vùng quan tâm (ROI) là hình chữ nhật bao quanh hai làn đường. Mỗi cấu hình chạy ba lần trên "
        "cùng một video dài 736 khung hình, dùng bốn luồng xử lý. Trong tên cấu hình, `full` là xử lý "
        "toàn khung hình, `crop` là cắt vùng hai làn mở rộng 5% mỗi phía, `wide` là mở rộng 10%; các số "
        "phía sau là chiều cao × chiều rộng đầu vào (một số duy nhất là đầu vào vuông). Thời gian ghi "
        "bằng mili giây (ms); tốc độ ghi bằng số khung hình xử lý mỗi giây.\n\n"
        + markdown(roi_headers, roi_rows)
        + "\n\nCấu hình `crop384x320` đạt 88,64 khung hình/giây, gấp 2,19 lần mức 40,50 khung hình/giây "
          "khi xử lý toàn khung hình; hai cấu hình cùng khớp 19 trong 27 vị trí đánh dấu thủ công nhưng "
          "bỏ sót những xe khác nhau. Cấu hình `wide384x320` đạt tốc độ cao nhất, 93,87 khung hình/giây, "
          "và khớp 18 trong 27 vị trí. Số vị trí khớp là số điểm xe đánh dấu nằm trong khung bao của xe "
          "đúng loại, đúng khung hình và đã gán làn; con số này không phải độ chính xác phát hiện xe đi "
          "sai làn. Số đoạn video là số kết quả nghi vấn do phần mềm tạo ra, không phải số vi phạm đã xác minh.\n\n"
        "## Kiểm tra ứng dụng với video trực tiếp và phát lại\n\n"
        "Ba phép đo dưới đây kiểm tra ứng dụng dùng mô hình PyTorch trên bộ xử lý đồ họa RTX 3060, tách "
        "riêng khỏi phép đo ROI ở trên. HLS là giao thức truyền phát video trực tiếp qua HTTP; PTS là "
        "dấu thời gian trình chiếu của từng khung hình. `recorded_hls_paced` là phát lại nguồn HLS đã "
        "ghi theo đúng PTS; `camera_hls` là nhận trực tiếp từ camera; `demo_paced_roi` là kiểm tra ứng "
        "dụng có cắt vùng ảnh.\n\n"
        + markdown(live_headers, live_rows)
        + "\n\nTỷ lệ xử lý bằng số khung hình đã xử lý chia cho số khung hình đã giải mã. Các phép đo "
          "này chỉ chạy một lần trong khoảng thời gian ngắn, chưa đo tải dài và chưa đo trực tiếp trên "
          "Raspberry Pi 5; số đoạn video không phải số vi phạm đã xác minh.\n"
    )


if __name__ == "__main__":
    val = validations()
    roi, points, measurements = benchmarks()
    streams = live()
    for name, rows in (("validation", val), ("roi", roi), ("live", streams)):
        write_csv(ROOT / f"{name}_comparison.csv", rows)
    (ROOT / "roi_points_scores.json").write_text(json.dumps(points, indent=2) + "\n")
    (ROOT / "roi_measurements.json").write_text(json.dumps(measurements, indent=2) + "\n")
    fresh = fresh_roi()
    (ROOT / "comparison.md").write_text(presentation(val, fresh, streams), encoding="utf-8")
