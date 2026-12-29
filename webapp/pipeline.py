"""Quy trình xử lý chính dùng cho bản thử nghiệm web.

Logic bám theo sổ tay phân tích: phát hiện và theo dõi bằng ByteTrack, gán làn,
xác nhận vi phạm theo chuỗi khung hình liên tiếp, xuất CSV, đoạn video và ảnh.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .capture import open_capture
from .config import Settings
from .inference import Tracker
from .sources import SourceError, check_live_status, is_youtube_url, resolve_stream_url

# FFmpeg đi kèm OpenCV (bản trong ảnh Docker) không tự tìm kho chứng chỉ CA của
# hệ thống, nên mở HTTP Live Streaming (HLS, giao thức truyền video phân đoạn)
# hoặc YouTube qua HTTPS có thể lỗi xác minh chứng chỉ. Chỉ đặt khi tệp CA có thật;
# biến môi trường đã có sẵn thì giữ nguyên.
_CA_FILE = Path("/etc/ssl/certs/ca-certificates.crt")
if _CA_FILE.is_file():
    os.environ.setdefault("SSL_CERT_FILE", str(_CA_FILE))
    os.environ.setdefault("SSL_CERT_DIR", str(_CA_FILE.parent))

VEHICLE_CLASSES = {
    "bicycle",
    "bus",
    "car",
    "motorbike",
    "truck",
    "van",
}

VEHICLE_LABELS_VI = {
    "car": "Ô tô",
    "bus": "Xe buýt",
    "truck": "Xe tải",
    "van": "Xe van",
    "motorbike": "Xe máy",
    "bicycle": "Xe đạp",
}
TWO_WHEEL_CLASSES = {"motorbike", "bicycle"}

# Chỉ xét nửa phải đường (chiều xe đi), cố định 2 làn: lane_1 (sát lề)
# dành cho xe hai bánh; lane_2 dành cho ô tô. lanes.json có thể ghi
# allowed_classes theo biển báo thực tế.
MOTORBIKE_LANE_CLASSES = {"motorbike", "bicycle"}
CAR_LANE_CLASSES = {"car", "bus", "truck", "van"}
LANE_COUNT = 2

# Chỉ tính vi phạm khi xe di chuyển từ dưới lên (theo quy ước giao thông
# Việt Nam); trường hợp đi từ trên xuống (ngược chiều) không tính.
MIN_DIRECTION_DELTA_Y = 20
RIGHT_DIRECTION_LANES = {"lane_1", "lane_2"}

# Hình thang gợi ý theo tỉ lệ khung hình: nửa phải đường, phối cảnh thu hẹp về xa.
# Thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái.
TRAPEZOID_FRACTIONS = (
    (0.58, 0.15),
    (0.70, 0.15),
    (0.88, 0.96),
    (0.48, 0.96),
)

LANE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
LANE_INDEX_RE = re.compile(r"^lane_(\d{1,2})$")
STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")


def lane_rule(name: str, allowed_classes: Any = None) -> set[str] | None:
    """Tập lớp được phép của làn.

    Ưu tiên allowed_classes khai báo trong lanes.json; nếu không có thì
    dùng mặc định: lane_1 cho xe máy/xe đạp, lane_2 cho ô tô.
    """
    if allowed_classes:
        return {str(item) for item in allowed_classes}
    match = LANE_INDEX_RE.fullmatch(str(name))
    if not match:
        return None
    number = int(match.group(1))
    if number == 1:
        return set(MOTORBIKE_LANE_CLASSES)
    if number == 2:
        return set(CAR_LANE_CLASSES)
    return None


class PipelineError(RuntimeError):
    """Lỗi dữ liệu đầu vào hoặc quy trình xử lý, được trả về khi phiên có trạng thái `error` (lỗi)."""


class JobCancelled(RuntimeError):
    """Phiên xử lý bị người dùng dừng giữa chừng."""


def is_stream_source(source: str | Path) -> bool:
    """Nguồn camera: địa chỉ URL theo giao thức RTSP/RTMP/HTTP (có tiền tố giao thức) hoặc đường dẫn tệp."""
    return str(source).strip().lower().startswith(STREAM_PREFIXES)


def resolve_media_source(source: str | Path) -> str:
    """Đổi đường liên kết YouTube thành URL luồng phát được; nguồn khác giữ nguyên."""
    try:
        return resolve_stream_url(str(source))
    except SourceError as exc:
        raise PipelineError(str(exc)) from exc


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_progress(
    job_dir: Path,
    stage: str,
    percent: float,
    message: str,
    frame: int | None = None,
) -> None:
    payload = {
        "stage": stage,
        "percent": round(max(0.0, min(100.0, float(percent))), 1),
        "message": message,
        "updated_at": time.time(),
    }
    if frame is not None:
        payload["frame"] = int(frame)
    _atomic_json(Path(job_dir) / "progress.json", payload)


def validate_lanes(raw: Any) -> list[dict[str, Any]]:
    """Kiểm tra tệp cấu hình làn (lanes.json) và trả về dữ liệu đã chuẩn hóa."""
    if not isinstance(raw, list) or len(raw) != LANE_COUNT:
        raise PipelineError(
            f"Tệp lanes.json phải có đúng {LANE_COUNT} làn (lane_1 và lane_2)"
        )

    lanes: list[dict[str, Any]] = []
    seen: set[str] = set()

    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise PipelineError(f"Phần tử làn {index + 1} phải là một đối tượng JSON")

        name = str(item.get("name", "")).strip()
        if not LANE_NAME_RE.fullmatch(name):
            raise PipelineError(
                f"Tên làn không hợp lệ: {name!r}. Dùng chữ, số, gạch dưới, tối đa 32 ký tự."
            )
        if name in seen:
            raise PipelineError(f"Tên làn bị trùng: {name}")
        if lane_rule(name) is None:
            raise PipelineError(
                f"Làn {name!r} chưa có quy tắc phân loại xe. Dùng lane_1 (xe máy/xe đạp) "
                "và lane_2 (ô tô)."
            )

        allowed_raw = item.get("allowed_classes")
        allowed: list[str] | None = None
        if allowed_raw is not None:
            if not isinstance(allowed_raw, (list, tuple)) or not allowed_raw:
                raise PipelineError(
                    f"Danh sách lớp xe được phép (allowed_classes) của làn {name} phải là mảng không rỗng"
                )
            parsed_allowed: set[str] = set()
            for class_name in allowed_raw:
                class_name = str(class_name).strip()
                if class_name not in VEHICLE_CLASSES:
                    raise PipelineError(
                        f"Lớp xe {class_name!r} của làn {name} không hợp lệ. "
                    "Mã lớp hợp lệ: bicycle (xe đạp), bus (xe buýt), car (ô tô), "
                    "motorbike (xe máy), truck (xe tải), van (xe van)."
                    )
                parsed_allowed.add(class_name)
            allowed = sorted(parsed_allowed)

        points = item.get("points")
        if not isinstance(points, (list, tuple)) or len(points) < 3:
            raise PipelineError(f"Làn {name} cần ít nhất 3 điểm")
        if len(points) > 100:
            raise PipelineError(f"Làn {name} có quá nhiều điểm")

        parsed: list[list[float]] = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise PipelineError(f"Điểm của làn {name} phải có dạng [x, y]")
            x, y = float(point[0]), float(point[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise PipelineError(f"Tọa độ làn {name} không hợp lệ")
            parsed.append([x, y])

        area = cv2.contourArea(np.asarray(parsed, dtype=np.float32))
        if area < 1:
            raise PipelineError(f"Đa giác của làn {name} không có diện tích")

        seen.add(name)
        lane: dict[str, Any] = {"name": name, "points": parsed}
        if allowed is not None:
            lane["allowed_classes"] = allowed
        lanes.append(lane)

    return lanes


def load_lanes(path: Path) -> list[dict[str, Any]]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PipelineError(f"Không tìm thấy tệp cấu hình làn (lanes.json): {path}") from exc
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Tệp cấu hình làn (lanes.json) không phải JSON hợp lệ: {exc}") from exc
    return validate_lanes(raw)


def scale_lanes(
    lanes: list[dict[str, Any]],
    src_width: int,
    src_height: int,
    dst_width: int,
    dst_height: int,
) -> list[dict[str, Any]]:
    """Thu phóng làn mẫu theo chiều rộng và chiều cao của video."""
    if src_width <= 0 or src_height <= 0 or dst_width <= 0 or dst_height <= 0:
        raise PipelineError("Kích thước video không hợp lệ")

    sx = dst_width / src_width
    sy = dst_height / src_height
    scaled: list[dict[str, Any]] = []
    for lane in lanes:
        points = [
            [
                round(max(0.0, min(dst_width - 1.0, float(x) * sx)), 2),
                round(max(0.0, min(dst_height - 1.0, float(y) * sy)), 2),
            ]
            for x, y in lane["points"]
        ]
        item: dict[str, Any] = {"name": lane["name"], "points": points}
        if lane.get("allowed_classes"):
            item["allowed_classes"] = list(lane["allowed_classes"])
        scaled.append(item)
    return validate_lanes(scaled)


def _lerp_point(a: list[float], b: list[float], t: float) -> list[float]:
    return [
        round(float(a[0]) + (float(b[0]) - float(a[0])) * t, 2),
        round(float(a[1]) + (float(b[1]) - float(a[1])) * t, 2),
    ]


def _parse_point(value: Any, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise PipelineError(f"{label} phải có dạng [x, y]")
    x, y = float(value[0]), float(value[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise PipelineError(f"{label} không hợp lệ")
    return [x, y]


def lanes_from_trapezoid(
    top_left: Any,
    top_right: Any,
    bottom_left: Any,
    bottom_right: Any,
) -> list[dict[str, Any]]:
    """Sinh cố định 2 làn từ một hình thang đường (4 đỉnh).

    Các đỉnh theo thứ tự trái/phải của từng cạnh. lane_1 là làn ngoài
    cùng bên phải (làn xe máy mặc định), lane_2 là làn ô tô bên trái.
    """
    tl = _parse_point(top_left, "Đỉnh trên-trái")
    tr = _parse_point(top_right, "Đỉnh trên-phải")
    bl = _parse_point(bottom_left, "Đỉnh dưới-trái")
    br = _parse_point(bottom_right, "Đỉnh dưới-phải")

    lanes: list[dict[str, Any]] = []
    for k in range(1, LANE_COUNT + 1):
        t0 = (k - 1) / LANE_COUNT
        t1 = k / LANE_COUNT
        top_a = _lerp_point(tr, tl, t0)
        top_b = _lerp_point(tr, tl, t1)
        bot_a = _lerp_point(br, bl, t0)
        bot_b = _lerp_point(br, bl, t1)
        lanes.append({"name": f"lane_{k}", "points": [top_a, top_b, bot_b, bot_a]})
    return validate_lanes(lanes)


def default_trapezoid(width: int, height: int) -> list[list[float]]:
    """Hình thang nửa phải đường: [trên-trái, trên-phải, dưới-phải, dưới-trái]."""
    w, h = max(1, int(width)), max(1, int(height))
    return [
        [round(w * fx, 1), round(h * fy, 1)] for fx, fy in TRAPEZOID_FRACTIONS
    ]


def trapezoid_from_lanes(
    lanes: list[dict[str, Any]], width: int, height: int
) -> list[list[float]]:
    """Bao hình thang của các làn đã có, theo đúng hệ tọa độ điểm ảnh của khung hình."""
    xs = [float(p[0]) for lane in lanes for p in lane["points"]]
    ys = [float(p[1]) for lane in lanes for p in lane["points"]]
    if not xs or not ys:
        return default_trapezoid(width, height)
    w, h = max(1, int(width)), max(1, int(height))
    pad_x, pad_y = w * 0.03, h * 0.03
    left = max(0.0, min(xs) - pad_x)
    right = min(w - 1.0, max(xs) + pad_x)
    top = max(0.0, min(ys) - pad_y)
    bottom = min(h - 1.0, max(ys) + pad_y)
    if right - left < 10 or bottom - top < 10:
        return default_trapezoid(width, height)
    return [
        [round(left, 1), round(top, 1)],
        [round(right, 1), round(top, 1)],
        [round(right, 1), round(bottom, 1)],
        [round(left, 1), round(bottom, 1)],
    ]


def probe_video(source: str | Path) -> dict[str, Any]:
    """Đọc thông tin từ tệp video hoặc luồng RTSP/RTMP/HTTP."""
    cap = open_capture(source)
    if not cap.isOpened():
        cap.release()
        raise PipelineError("Không mở được video. Hãy thử MP4/H.264.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise PipelineError("Video không có kích thước hợp lệ")
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0

    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": max(0, frame_count),
    }


def pick_device(requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001, S110 - không có torch/GPU thì dùng CPU
        pass
    return "cpu"


def prepare_lanes(lanes: list[dict[str, Any]]) -> list[tuple[str, np.ndarray]]:
    """Chuyển đa giác sang mảng số nguyên 32 bit một lần, dùng lại cho mọi lượt phát hiện."""
    return [
        (str(lane["name"]), np.asarray(lane["points"], dtype=np.int32))
        for lane in lanes
    ]


def lane_for_point(x: float, y: float, prepared: list[tuple[str, np.ndarray]]) -> str:
    for name, points in prepared:
        if cv2.pointPolygonTest(points, (float(x), float(y)), False) >= 0:
            return name
    return "unknown"


def get_lane_name(x: float, y: float, lanes: list[dict[str, Any]]) -> str:
    return lane_for_point(x, y, prepare_lanes(lanes))


def assign_lane_names(df: pd.DataFrame, lanes: list[dict[str, Any]]) -> pd.DataFrame:
    result = df.copy()
    prepared = prepare_lanes(lanes)
    result["lane_name"] = [
        lane_for_point(x, y, prepared)
        for x, y in zip(result["bottom_x"].tolist(), result["bottom_y"].tolist())
    ]
    return result


def is_wrong_lane(
    class_name: str,
    lane_name: str,
    allowed_classes: Any = None,
) -> bool:
    if lane_name == "unknown" or class_name not in VEHICLE_CLASSES:
        return False
    allowed = lane_rule(lane_name, allowed_classes)
    if allowed is None:
        return False
    return class_name not in allowed


def describe_violation(
    class_name: str,
    lane_name: str,
    allowed_classes: Any = None,
) -> str:
    """Câu tiếng Việt ngắn cho một vi phạm (giả định xe đã sai làn)."""
    vehicle = VEHICLE_LABELS_VI.get(class_name, class_name)
    if allowed_classes:
        return f"{vehicle} đi vào {lane_name} không đúng loại xe"
    match = LANE_INDEX_RE.fullmatch(str(lane_name))
    number = int(match.group(1)) if match else 0
    if class_name in TWO_WHEEL_CLASSES and number >= 2:
        return f"{vehicle} đi vào làn ô tô ({lane_name})"
    if class_name not in TWO_WHEEL_CLASSES and number == 1:
        return f"{vehicle} đi vào làn xe máy ({lane_name})"
    return f"{vehicle} đi sai làn ({lane_name})"


def violation_label(
    class_name: str,
    lane_name: str,
    allowed_classes: Any = None,
) -> str:
    if not is_wrong_lane(class_name, lane_name, allowed_classes):
        return ""
    return describe_violation(class_name, lane_name, allowed_classes)


def track_moves_up(df: pd.DataFrame, track_id: int, min_delta_y: int = MIN_DIRECTION_DELTA_Y) -> bool:
    """Phương tiện di chuyển từ dưới lên (giá trị bottom_y giảm) nếu chênh lệch vượt ngưỡng."""
    group = df[df["track_id"] == track_id]
    if len(group) < 2:
        return False
    ordered = group.sort_values("frame")
    delta_y = float(ordered["bottom_y"].iloc[-1]) - float(ordered["bottom_y"].iloc[0])
    return delta_y < -min_delta_y


def confirm_violations(
    df: pd.DataFrame,
    min_frames: int,
    lane_rules: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Gán run_id và chỉ xác nhận chuỗi vi phạm đủ dài, liên tiếp."""
    result = df.copy()
    if result.empty:
        result["wrong_lane"] = pd.Series(dtype="bool")
        result["violation_type"] = pd.Series(dtype="object")
        result["violation_label"] = pd.Series(dtype="object")
        result["has_violation"] = pd.Series(dtype="bool")
        result["run_id"] = pd.Series(dtype="int64")
        result["confirmed_violation"] = pd.Series(dtype="bool")
        return result

    rules = lane_rules or {}
    result = result.sort_values(["track_id", "frame"]).reset_index(drop=True)

    # Chỉ tính vi phạm khi phương tiện di chuyển từ dưới lên và nằm trên
    # nửa phải đường (theo quy ước giao thông Việt Nam).
    up_tracks = {
        int(track_id)
        for track_id in result["track_id"].unique()
        if track_moves_up(result, int(track_id))
    }

    wrong_lane: list[bool] = []
    labels: list[str] = []
    for track_id, class_name, lane_name in zip(
        result["track_id"].tolist(),
        result["class_name"].tolist(),
        result["lane_name"].tolist(),
    ):
        allowed = rules.get(lane_name)
        is_wrong = is_wrong_lane(class_name, lane_name, allowed)
        if is_wrong and not (
            int(track_id) in up_tracks and lane_name in RIGHT_DIRECTION_LANES
        ):
            is_wrong = False
        wrong_lane.append(is_wrong)
        labels.append(describe_violation(class_name, lane_name, allowed) if is_wrong else "")
    result["wrong_lane"] = wrong_lane
    result["violation_label"] = labels
    result["violation_type"] = np.where(result["wrong_lane"], "wrong_lane", "none")
    result["has_violation"] = result["wrong_lane"]

    same_state = (
        result.groupby("track_id")["wrong_lane"].shift().eq(result["wrong_lane"])
        & result.groupby("track_id")["class_name"].shift().eq(result["class_name"])
    )
    consecutive = result.groupby("track_id")["frame"].diff().eq(1)
    result["run_id"] = (
        (~(same_state & consecutive)).groupby(result["track_id"]).cumsum()
    )

    run_frames = result.groupby(["track_id", "run_id"])["frame"].transform("size")
    result["confirmed_violation"] = result["wrong_lane"] & (run_frames >= int(min_frames))
    return result


def summarize_violations(detail: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "track_id",
        "class_name",
        "violation_type",
        "violation_label",
        "first_frame",
        "last_frame",
        "violation_frames",
        "violation_runs",
        "lanes_used",
    ]
    if detail.empty:
        return pd.DataFrame(columns=columns)

    return (
        detail.groupby(["track_id", "class_name", "violation_type"])
        .agg(
            first_frame=("frame", "min"),
            last_frame=("frame", "max"),
            violation_frames=("frame", "count"),
            violation_runs=("run_id", "nunique"),
            lanes_used=("lane_name", lambda values: ",".join(sorted(set(values)))),
            violation_label=(
                "violation_label",
                lambda values: " · ".join(sorted({v for v in values if v})),
            ),
        )
        .reset_index()
    )


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", force_ascii=False))


def _detect_and_track(
    source: str | Path,
    weights: Path,
    device: str,
    conf: float,
    imgsz: int | tuple[int, int],
    max_frames: int,
    total_frames: int,
    on_frame: Callable[[int], None] | None = None,
    lanes: list[dict[str, Any]] | None = None,
    roi_padding: float | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    tracker = Tracker(weights, device, conf, imgsz, lanes, roi_padding)
    rows: list[dict[str, Any]] = []
    timing = Counter()
    started = reported = time.perf_counter()
    cap = open_capture(source)
    frame_id = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    last_pts = -1.
    try:
        while not max_frames or frame_id < max_frames:
            if should_stop is not None and should_stop():
                raise JobCancelled("Người dùng đã dừng.")
            begin = time.perf_counter()
            ok, original = cap.read()
            if not ok:
                break
            timing["decode"] += (time.perf_counter() - begin) * 1000
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(pts) or pts <= last_pts:
                pts = frame_id / fps if math.isfinite(fps) and fps > 0 else None
            last_pts = pts if pts is not None else -1.
            frame_id += 1
            observations, speed = tracker(original, frame_id, 0, pts)
            rows.extend(observations)
            timing.update(speed)
            now = time.perf_counter()
            if frame_id == 20:
                warm = now
            if on_frame is not None and (now - reported >= 1 or frame_id == total_frames):
                on_frame(frame_id)
                reported = now
    finally:
        cap.release()

    elapsed = time.perf_counter() - started
    if frame_id == 0:
        raise PipelineError("Không đọc được khung hình từ video")

    stats = {
        "frames_processed": frame_id,
        "detections": len(rows),
        "elapsed_sec": round(elapsed, 3),
        "runtime": tracker.info,
        **{f"{k}_mean_ms": v / frame_id for k, v in timing.items()},
        "steady_track_fps": (frame_id - 20) / (now - warm) if frame_id > 20 else None,
        "processed_total": frame_id,
        "decoded_total": frame_id,
        "dropped_inference_total": 0,
        "end_to_end_fps": round(frame_id / elapsed, 2) if elapsed > 0 else None,
    }
    columns = ["frame", "pts_sec", "source_epoch", "track_id", "class_name", "confidence",
               "x1", "y1", "x2", "y2", "center_x", "center_y", "bottom_x", "bottom_y"]
    return pd.DataFrame(rows, columns=columns), stats


def _safe_stem(track_id: int, class_name: str, violation_type: str, event: int) -> str:
    safe_class = re.sub(r"[^A-Za-z0-9_-]", "_", class_name)
    safe_type = re.sub(r"[^A-Za-z0-9_-]", "_", violation_type)
    return f"id_{int(track_id)}_{safe_class}_{safe_type}_event{int(event)}"


def _transcode(src: Path, dst: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    try:
        subprocess.run(command, check=True, timeout=120, capture_output=True)
    except (subprocess.SubprocessError, OSError):
        return False
    return dst.is_file() and dst.stat().st_size > 0


def _annotate_frame(
    frame: np.ndarray,
    lanes: list[dict[str, Any]],
    row: pd.Series,
    track_id: int,
    class_name: str,
    violation_type: str,
    event: int,
) -> np.ndarray:
    overlay = frame.copy()
    for lane in lanes:
        pts = np.asarray(lane["points"], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (16, 120, 90))
        cv2.polylines(frame, [pts], True, (30, 180, 120), 2, cv2.LINE_AA)
        x, y = pts[0]
        cv2.putText(
            frame,
            lane["name"],
            (int(x) + 4, max(16, int(y) + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (30, 180, 120),
            1,
            cv2.LINE_AA,
        )
    frame = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)

    x1, y1 = int(row["x1"]), int(row["y1"])
    x2, y2 = int(row["x2"]), int(row["y2"])
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(
        frame,
        f"Mã {track_id} | {VEHICLE_LABELS_VI.get(class_name, class_name)} | sai làn | lượt {event}",
        (x1, max(18, y1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    return frame


def _save_clips(
    source: str | Path,
    detail: pd.DataFrame,
    lanes: list[dict[str, Any]],
    job_dir: Path,
    fps: float,
    on_progress: Callable[[int, int], None] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Xuất mỗi chuỗi vi phạm thành một đoạn video, đọc nguồn đúng một lần.

    Bản cũ mở lại video hoặc luồng cho từng đoạn video. Với RTSP, cách đó vừa
    chậm vừa sai (luồng trực tiếp không phát lại khung hình cũ). Ở đây mọi
    đối tượng ghi hình được ghi song song trong một lượt đọc tuần tự.
    """
    if detail.empty:
        return []

    clips_dir = job_dir / "clips"
    thumbs_dir = job_dir / "thumbs"
    clips_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    cap = open_capture(source)
    if not cap.isOpened():
        cap.release()
        raise PipelineError("Không mở được nguồn video để xuất đoạn video")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width <= 0 or frame_height <= 0:
        cap.release()
        raise PipelineError("Video không có kích thước hợp lệ để xuất đoạn video")
    if fps <= 0:
        fps = 25.0

    detail = detail.copy()
    for column in ("frame", "track_id", "run_id"):
        detail[column] = detail[column].astype(int)
    detail = detail.sort_values(["track_id", "run_id"])

    events: list[dict[str, Any]] = []
    run_ordinals: dict[int, int] = {}
    for (track_id, class_name, violation_type, run_id), group in detail.groupby(
        ["track_id", "class_name", "violation_type", "run_id"],
        sort=False,
    ):
        track_id = int(track_id)
        run_id = int(run_id)
        run_ordinals[track_id] = run_ordinals.get(track_id, 0) + 1
        event = run_ordinals[track_id]
        stem = _safe_stem(track_id, class_name, violation_type, event)
        final_path = clips_dir / f"{stem}.mp4"
        tmp_path = clips_dir / f".{stem}.tmp.mp4"
        thumb_path = thumbs_dir / f"{stem}.jpg"

        events.append(
            {
                "order": len(events),
                "track_id": track_id,
                "class_name": str(class_name),
                "violation_type": str(violation_type),
                "event": event,
                "start_frame": int(group["frame"].min()),
                "end_frame": int(group["frame"].max()),
                "frames": len(group),
                "bbox_by_frame": {
                    int(row["frame"]): row for _, row in group.iterrows()
                },
                "writer": None,
                "tmp_path": tmp_path,
                "final_path": final_path,
                "thumb_path": thumb_path,
                "thumb_written": False,
            }
        )

    total = len(events)
    completed = 0
    finalized: set[int] = set()

    def event_payload(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "track_id": item["track_id"],
            "class_name": item["class_name"],
            "violation_type": item["violation_type"],
            "event": item["event"],
            "first_frame": item["start_frame"],
            "last_frame": item["end_frame"],
            "frames": item["frames"],
            "label": item.get("label", ""),
            "clip": item["final_path"].name,
            "thumbnail": (
                item["thumb_path"].name if item["thumb_path"].is_file() else None
            ),
        }

    def finish(index: int) -> None:
        nonlocal completed
        if index in finalized:
            return
        finalized.add(index)
        item = events[index]
        writer = item["writer"]
        if writer is None:
            # Chưa kịp mở (luồng kết thúc sớm): không có đoạn video.
            item["ok"] = False
            completed += 1
            if on_progress is not None:
                on_progress(completed, total)
            return
        writer.release()

        ok = item["tmp_path"].is_file() and item["tmp_path"].stat().st_size > 0
        if ok:
            converted = item["final_path"].with_suffix(".h264.tmp.mp4")
            if not _transcode(item["tmp_path"], converted):
                converted.unlink(missing_ok=True)
                item["tmp_path"].replace(item["final_path"])
            else:
                converted.replace(item["final_path"])
                item["tmp_path"].unlink(missing_ok=True)
            ok = item["final_path"].is_file() and item["final_path"].stat().st_size > 0
        else:
            item["tmp_path"].unlink(missing_ok=True)
        item["ok"] = ok

        completed += 1
        if on_progress is not None:
            on_progress(completed, total)
        if ok and on_event is not None:
            on_event(event_payload(item))

    ordered = sorted(
        range(total),
        key=lambda i: (events[i]["start_frame"], events[i]["track_id"], events[i]["event"]),
    )
    min_start = min(item["start_frame"] for item in events)
    max_end = max(item["end_frame"] for item in events)

    if is_stream_source(source):
        stream_source = True
        frame_id = 0
    else:
        stream_source = False
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min_start - 1))
        frame_id = min_start - 1

    active: list[int] = []
    next_pos = 0
    cancelled = False
    try:
        while frame_id < max_end:
            if should_stop is not None and should_stop():
                raise JobCancelled("Người dùng đã dừng.")
            # Tệp video: nhảy qua khoảng trống giữa các đoạn thay vì đọc mọi khung hình.
            if not active and not stream_source and next_pos < total:
                target = max(1, events[ordered[next_pos]]["start_frame"])
                if frame_id < target - 1 and cap.set(cv2.CAP_PROP_POS_FRAMES, target - 1):
                    frame_id = target - 1

            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1

            while next_pos < total and events[ordered[next_pos]]["start_frame"] <= frame_id:
                active.append(ordered[next_pos])
                next_pos += 1

            still_active: list[int] = []
            for index in active:
                item = events[index]
                if frame_id > item["end_frame"]:
                    finish(index)
                    continue

                if item["writer"] is None:
                    writer = cv2.VideoWriter(
                        str(item["tmp_path"]),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (frame_width, frame_height),
                    )
                    if not writer.isOpened():
                        writer.release()
                        raise PipelineError(
                            f"Không tạo được đoạn video: {item['final_path'].stem}"
                        )
                    item["writer"] = writer

                row = item["bbox_by_frame"].get(frame_id)
                output = frame
                if row is not None:
                    output = _annotate_frame(
                        frame,
                        lanes,
                        row,
                        item["track_id"],
                        item["class_name"],
                        item["violation_type"],
                        item["event"],
                    )
                    if not item["thumb_written"]:
                        cv2.imwrite(str(item["thumb_path"]), output)
                        item["thumb_written"] = True

                item["writer"].write(output)
                still_active.append(index)

            active = still_active
            if next_pos >= total and not active:
                break
    except JobCancelled:
        cancelled = True
        raise
    finally:
        cap.release()
        if cancelled:
            # Dừng: bỏ các đoạn video đang ghi dở, giữ đoạn video đã xong.
            for item in events:
                if item["writer"] is not None:
                    item["writer"].release()
                    item["writer"] = None
                item["tmp_path"].unlink(missing_ok=True)
        else:
            for index in range(total):
                if index not in finalized:
                    finish(index)

    result = [
        event_payload(item)
        for item in sorted(events, key=lambda entry: entry["order"])
        if item.get("ok")
    ]
    return result


def run_pipeline(
    job_dir: Path,
    source: str | Path,
    lanes_path: Path,
    *,
    weights: Path,
    min_frames: int,
    max_frames: int,
    conf: float,
    imgsz: int | tuple[int, int],
    device: str,
    roi_padding: float | None = None,
    lane_reference: tuple[int, int] | None = None,
    should_stop: Callable[[], bool] | None = None,
    evidence_cache_sec: int = Settings.evidence_cache_sec,
    evidence_cache_mib: int = Settings.evidence_cache_mib,
) -> dict[str, Any]:
    job_dir = Path(job_dir)
    pipeline_started = time.perf_counter()
    lanes_path = Path(lanes_path)

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise JobCancelled("Người dùng đã dừng.")

    write_progress(job_dir, "probing", 2, "Đang đọc video")
    lanes = load_lanes(lanes_path)
    check_stop()
    resolved_device = pick_device(device)
    if is_stream_source(source):
        from urllib.parse import urlsplit

        from .live import run_live

        vod = urlsplit(str(source)).path.lower().endswith((".mp4", ".webm", ".mov", ".mkv"))
        if is_youtube_url(str(source)):
            status = check_live_status(str(source), timeout=8)
            if status.get("live") is False:
                source = status.get("available_recording_url") or source
                vod = True
                write_progress(job_dir, "probing", 3, "Nguồn trực tiếp đã kết thúc; chuyển sang video lưu trữ")
        if not vod:
            return run_live(job_dir, source, lanes, weights=weights, device=resolved_device,
                            conf=conf, imgsz=imgsz, roi_padding=roi_padding, min_frames=min_frames,
                            max_frames=max_frames, check_stop=check_stop, lane_reference=lane_reference,
                            evidence_cache_sec=evidence_cache_sec, evidence_cache_mib=evidence_cache_mib)
    source = resolve_media_source(source)
    info = probe_video(source)
    if lane_reference:
        # YouTube đã ngừng phát: bản ghi có thể khác kích thước khung vẽ.
        lanes = scale_lanes(lanes, *lane_reference, info["width"], info["height"])
        _atomic_json(lanes_path, lanes)

    total = info["frame_count"]
    if max_frames and total:
        total = min(total, int(max_frames))
    if not total:
        total = int(max_frames) if max_frames else 1

    write_progress(job_dir, "tracking", 5, "Đang phát hiện và theo dõi phương tiện", frame=0)

    def on_frame(frame_id: int) -> None:
        percent = 5 + (frame_id / max(1, total)) * 65
        label = f"{frame_id}/{total}" if max_frames else str(frame_id)
        write_progress(
            job_dir,
            "tracking",
            percent,
            f"Đang theo dõi khung hình {label}",
            frame=frame_id,
        )

    positions, stats = _detect_and_track(
        source=source, weights=weights, device=resolved_device, conf=conf, imgsz=imgsz,
        max_frames=max_frames, total_frames=total, on_frame=on_frame, lanes=lanes,
        roi_padding=roi_padding, should_stop=should_stop,
    )

    positions.to_csv(job_dir / "vehicle_positions_by_frame.csv", index=False)
    check_stop()

    write_progress(job_dir, "rules", 72, "Đang áp dụng quy tắc đi sai làn")
    rule_start = time.perf_counter()
    full = assign_lane_names(positions, lanes)
    lane_rules = {lane["name"]: lane.get("allowed_classes") for lane in lanes}
    full = confirm_violations(full, min_frames, lane_rules)
    detail = full[full["confirmed_violation"]].copy()
    summary = summarize_violations(detail)
    stats["rules_sec"] = time.perf_counter() - rule_start

    detail.to_csv(job_dir / "traffic_violations_detail.csv", index=False)
    summary.to_csv(job_dir / "traffic_violations_summary.csv", index=False)
    check_stop()

    events_meta: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "source": "recording" if is_stream_source(source) else source,
        "video": {
            **info,
            "frames_processed": stats["frames_processed"],
            "is_live": False,
        },
        "settings": {
            "weights": weights.name,
            "device": stats["runtime"]["device"],
            "imgsz": imgsz,
            "conf": conf,
            "min_frames": int(min_frames),
            "max_frames": int(max_frames),
        },
        "metrics": {
            **stats,
            "tracks": positions["track_id"].nunique(),
            "violation_tracks": detail["track_id"].nunique() if not detail.empty else 0,
            "violation_frames": len(detail),
            "violation_events": 0,
            "clips": 0,
        },
        "summary": _records(summary),
        "events": events_meta,
    }
    _atomic_json(job_dir / "meta.json", meta)

    write_progress(job_dir, "clips", 80, "Đang tạo đoạn video được đánh dấu")

    def on_clip(index: int, count: int) -> None:
        write_progress(
            job_dir,
            "clips",
            80 + (index / max(1, count)) * 15,
            f"Đang xuất đoạn video {index}/{count}",
        )

    def on_event(event: dict[str, Any]) -> None:
        # Mỗi đoạn video xong được đưa ngay vào siêu dữ liệu để giao diện hiện dần.
        events_meta.append(event)
        meta["metrics"]["violation_events"] = len(events_meta)
        meta["metrics"]["clips"] = len(events_meta)
        _atomic_json(job_dir / "meta.json", meta)

    export_start = time.perf_counter()
    _save_clips(
        source=source, detail=detail, lanes=lanes, job_dir=job_dir, fps=info["fps"],
        on_progress=on_clip, on_event=on_event, should_stop=should_stop,
    )
    meta["metrics"]["clips_sec"] = time.perf_counter() - export_start

    meta["metrics"]["violation_events"] = len(events_meta)
    meta["metrics"]["clips"] = len(events_meta)
    # Tốc độ khung hình/giây thực tế từ đầu đến cuối: gồm cả theo dõi và xuất đoạn video.
    total_elapsed = time.perf_counter() - pipeline_started
    meta["metrics"]["tracking_sec"] = stats["elapsed_sec"]
    meta["metrics"]["elapsed_sec"] = round(total_elapsed, 3)
    meta["metrics"]["end_to_end_fps"] = (
        round(stats["frames_processed"] / total_elapsed, 2) if total_elapsed > 0 else None
    )
    _atomic_json(job_dir / "meta.json", meta)
    write_progress(job_dir, "done", 100, "Hoàn tất")
    return meta
