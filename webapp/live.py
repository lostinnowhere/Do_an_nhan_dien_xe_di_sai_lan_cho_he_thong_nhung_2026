"""Xác nhận theo thời gian quan sát; chỉ mã hóa đoạn video cho lượt vi phạm đã xác nhận."""

import csv
import json
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from tempfile import SpooledTemporaryFile

import cv2
import numpy as np

from .capture import LiveCapture
from .config import Settings
from .inference import Tracker, lane_roi
from .pipeline import (
    PipelineError,
    _annotate_frame,
    _atomic_json,
    _safe_stem,
    direction_threshold,
    lane_for_point,
    prepare_lanes,
    scale_lanes,
    violation_label,
    write_progress,
)
from .preview import Preview
from .sources import select_live_format


class FrameCache:
    """Lịch sử, các xe đang theo dõi và bộ mã hóa dùng chung một ảnh mỗi khung."""

    def __init__(self, seconds=Settings.evidence_cache_sec, max_bytes=Settings.evidence_cache_mib << 20):
        self.seconds = seconds
        self.max_bytes = max_bytes
        self.history = deque()
        self.images = {}
        self.refs = Counter()
        self.nbytes = 0

    def release(self, seq):
        self.refs[seq] -= 1
        if not self.refs[seq]:
            del self.refs[seq]
            self.nbytes -= self.images.pop(seq).nbytes

    def clear(self):
        while self.history:
            self.release(self.history.popleft()[1])

    def add(self, packet):
        size = packet.image.nbytes
        while self.history and (packet.pts - self.history[0][0] >= self.seconds
                                or self.nbytes + size > self.max_bytes):
            self.release(self.history.popleft()[1])
        if self.nbytes + size > self.max_bytes:
            return False
        self.history.append((packet.pts, packet.seq))
        self.images[packet.seq] = packet.image
        self.refs[packet.seq] = 1
        self.nbytes += size
        return True


def encode_clip(root, lanes, event, samples):
    """Giữ thời gian giữa các quan sát, kể cả khi bị mất khung hình."""
    import av

    stem = _safe_stem(event["track_id"], event["class_name"], "wrong_lane", event["event"])
    final = root / "clips" / f"{stem}.mp4"
    tmp = final.with_suffix(".tmp.mp4")
    thumb = root / "thumbs" / f"{stem}.jpg"
    clock = Fraction(1, 90000)
    started = time.perf_counter()
    try:
        with av.open(str(tmp), "w") as out:
            stream = out.add_stream("libx264", options={"preset": "veryfast", "crf": "20"})
            stream.time_base = stream.codec_context.time_base = clock
            stream.codec_context.thread_count = 2
            last = -1
            for row, image in samples:
                if last < 0:
                    stream.height, stream.width = image.shape[:2]
                    stream.pix_fmt = "yuv420p" if not (stream.width % 2 or stream.height % 2) else "yuv444p"
                # Hàm vẽ sửa ảnh tại chỗ; mỗi xe cần bản vẽ riêng.
                annotated = _annotate_frame(image.copy(), lanes, row, event["track_id"],
                                            event["class_name"], "wrong_lane", event["event"])
                if last < 0:
                    cv2.imwrite(str(thumb), annotated)
                frame = av.VideoFrame.from_ndarray(annotated, format="bgr24")
                frame.time_base = clock
                last = max(last + 1, round((row["pts_sec"] - samples[0][0]["pts_sec"]) / clock))
                frame.pts = last
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        tmp.replace(final)
        return {"clip": final.name, "thumbnail": thumb.name if thumb.is_file() else None,
                "evidence": "ready", "encoded": len(samples), "bytes": final.stat().st_size,
                "encode_ms": (time.perf_counter() - started) * 1000}
    finally:
        tmp.unlink(missing_ok=True)


class LiveRules:
    """Mỗi lượt vi phạm liên tục chỉ có một mã định danh, không phụ thuộc tốc độ đọc."""

    def __init__(self, lanes, min_frames, on_confirm, on_finish, on_row, *, cache=None):
        self.cache = cache if cache is not None else FrameCache()
        self.prepared = prepare_lanes(lanes)
        self.rules = {l["name"]: l.get("allowed_classes") for l in lanes}
        self.duration = min_frames / 25  # Quy ước cũ: 10 khung hình ở 25 khung hình/giây → ngưỡng thời gian 0,4 giây
        self.on_confirm, self.on_finish = on_confirm, on_finish
        self.on_row = on_row
        self.active = {}
        self.confirmed = self.dropped = 0
        self.epoch = None

    def _finish(self, key):
        state = self.active.pop(key)
        try:
            if state["event"]:
                samples = [(row, self.cache.images[row["frame"]]) for _, row in state["samples"]]
                missing = state["count"] - len(samples)
                self.dropped += missing
                state["event"]["incomplete"] = bool(missing)
                self.on_finish(state["event"], samples)
        finally:
            state["pending"].close()
            for _, row in state["samples"]:
                self.cache.release(row["frame"])

    def close(self):
        for key in list(self.active):
            self._finish(key)
        self.cache.clear()

    def update(self, packet, rows):
        now = packet.pts
        if self.epoch != packet.epoch:
            self.close()
            self.epoch = packet.epoch
        for key, state in list(self.active.items()):
            if not 0 < now - state["last"] <= .5:
                self._finish(key)
        observations = []
        for row in rows:
            lane = lane_for_point(row["bottom_x"], row["bottom_y"], self.prepared)
            row["lane_name"] = lane
            label = violation_label(row["class_name"], lane, self.rules.get(lane))
            key = row["track_id"]
            if key in self.active and self.active[key]["label"] != label:
                self._finish(key)
            if not label:
                continue
            if key not in self.active:
                self.active[key] = {
                    "label": label, "start": now, "first": row["frame"], "y": row["bottom_y"],
                    "count": 0, "samples": deque(), "event": None,
                    # Xe đứng lâu: chuyển các dòng chờ xác nhận sang tệp tạm thay vì bỏ dòng.
                    "pending": SpooledTemporaryFile(max_size=256 << 10, mode="w+t", encoding="utf-8"),
                }
            state = self.active[key]
            # Chỉ trượt cửa sổ khi thấy lại xe, không tính thời gian chờ mất dấu.
            samples = state["samples"]
            while samples and now - samples[0][0] >= self.cache.seconds - 1e-9:
                self.cache.release(samples.popleft()[1]["frame"])
            observations.append((row, state))

        cached = self.cache.add(packet)
        for row, state in observations:
            state["last"] = now
            state["count"] += 1
            samples = state["samples"]
            if cached:
                self.cache.refs[packet.seq] += 1
                samples.append((now, row))
            if state["event"] is None:
                pending = state["pending"]
                pending.write(json.dumps(row, ensure_ascii=False) + "\n")
                if (state["count"] < 3 or now - state["start"] + 1e-9 < self.duration
                        or state["y"] - row["bottom_y"] <= direction_threshold(packet.image.shape[0])):
                    continue
                self.confirmed += 1
                key = row["track_id"]
                state["event"] = {
                    "id": f"{packet.epoch}:{key}:{self.confirmed}", "event": self.confirmed,
                    "track_id": key, "class_name": row["class_name"], "label": state["label"],
                    "lane": row["lane_name"],
                    "violation_type": "wrong_lane", "first_frame": state["first"],
                    "first_pts": state["start"], "evidence": "pending",
                }
                self.on_confirm(state["event"])
                pending.seek(0)
                for line in pending:
                    self.on_row(state["event"], json.loads(line))
                pending.close()
            else:
                self.on_row(state["event"], row)
            state["event"].update(last_frame=row["frame"], frames=state["count"], last_pts=now,
                                  incomplete=len(samples) < state["count"])


def youtube_lane_format(source, lanes, reference, imgsz, padding):
    """Tính hệ số thu phóng trước khi YOLO thêm viền để giữ tỷ lệ ảnh."""
    height, width = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz

    def resize_factor(w, h):
        try:
            scaled = scale_lanes(lanes, *reference, w, h)
        except PipelineError:
            # Đa giác quá nhỏ có thể mất diện tích ở độ phân giải thấp.
            return float("inf")
        x0, y0, x1, y1 = lane_roi(scaled, w, h, padding)
        return min(width / (x1 - x0), height / (y1 - y0))

    return select_live_format(source, resize_factor)


def run_live(root: Path, source, lanes, *, weights, device, conf, imgsz, roi_padding,
             min_frames, max_frames, check_stop, paced=False, lane_reference=None, class_vote=False,
             on_preview=None, cpu_threads=None,
             evidence_cache_sec=Settings.evidence_cache_sec, evidence_cache_mib=Settings.evidence_cache_mib):
    """Không mở camera lần hai; tệp CSV được ghi dần, siêu dữ liệu giữ 200 lượt gần nhất."""
    for folder in ("clips", "thumbs"):
        (root / folder).mkdir(exist_ok=True)
    youtube_format = None
    roi_padding = .05 if roi_padding is None else roi_padding
    if lane_reference:
        youtube_format = youtube_lane_format(source, lanes, lane_reference, imgsz, roi_padding)
        check_stop()
        lanes = scale_lanes(lanes, *lane_reference, youtube_format["width"], youtube_format["height"])
        _atomic_json(root / "lanes.json", lanes)
    tracker = Tracker(weights, device, conf, imgsz, lanes, roi_padding, class_vote, cpu_threads)
    events, tasks = deque(maxlen=200), deque()
    elapsed_ms = Counter()
    times, ages = deque(maxlen=512), deque(maxlen=2048)
    count = detections = encoded = failures = saved = dropped = disk = 0
    start = last_report = time.perf_counter()
    capture = LiveCapture(source, paced=paced, youtube_format=youtube_format)
    cache = FrameCache(evidence_cache_sec, evidence_cache_mib << 20)
    tracker.info.update(evidence_cache_sec=cache.seconds, evidence_cache_mib=evidence_cache_mib)
    meta = {"source": "camera", "settings": tracker.info, "summary": [], "metrics": {}}
    with (root / "vehicle_positions_by_frame.csv").open("w", newline="") as positions, \
            (root / "traffic_violations_summary.csv").open("w", newline="") as summary, \
            (root / "traffic_violations_detail.csv").open("w", newline="") as detail, \
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="lane-clip") as pool, \
            Preview(prepare_lanes(lanes), on_preview) as preview:
        columns = ["frame", "pts_sec", "source_epoch", "track_id", "class_name", "confidence",
                   "x1", "y1", "x2", "y2", "center_x", "center_y", "bottom_x", "bottom_y", "lane_name"]
        if class_vote:
            columns.append("raw_class_name")
        writer = csv.DictWriter(positions, columns)
        writer.writeheader()
        detail_writer = csv.DictWriter(detail, [*columns, "event", "violation_type"])
        detail_writer.writeheader()
        summary_writer = csv.DictWriter(summary, ["track_id", "class_name", "violation_type", "event",
                                                  "first_frame", "last_frame", "frames", "first_pts",
                                                  "last_pts", "incomplete", "evidence"], extrasaction="ignore")
        summary_writer.writeheader()

        def confirmed_row(event, row):
            detail_writer.writerow({**row, "event": event["event"], "violation_type": "wrong_lane"})

        def finish(event, samples):
            nonlocal failures
            if not samples:
                event.update(evidence="failed", incomplete=True)
                failures += 1
                summary_writer.writerow(event)
                return
            # Khung chờ xuất vẫn tính vào ngân sách RAM, kể cả khi nhiều xe kết thúc cùng lúc.
            frames = [row["frame"] for row, _ in samples]
            cache.refs.update(frames)
            tasks.append((event, frames, pool.submit(encode_clip, root, lanes, dict(event), samples)))

        def collect(wait=False):
            nonlocal saved, encoded, disk, failures, dropped
            # Chỉ chờ bộ mã hóa khi kết thúc phiên, tránh chặn luồng phân tích.
            while tasks:
                event, frames, future = tasks[0]
                if not wait and not future.done():
                    break
                tasks.popleft()
                try:
                    event.update(future.result())
                except Exception:  # noqa: BLE001 - giữ lượt vi phạm cả khi bộ mã hóa hoặc ổ đĩa lỗi
                    event.update(evidence="failed", incomplete=True)
                    failures += 1
                    dropped += len(frames)
                else:
                    encoded += event["encoded"]
                    elapsed_ms["encode"] += event["encode_ms"]
                    disk += event["bytes"]
                    saved += 1
                for seq in frames:
                    cache.release(seq)
                summary_writer.writerow(event)

        rules = LiveRules(lanes, min_frames, events.append, finish, confirmed_row, cache=cache)

        def report():
            nonlocal last_report
            last_report = time.perf_counter()
            sec = max(last_report - start, 1e-6)
            stats = {f"{k}_mean_ms": v / max(1, encoded if k == "encode" else count)
                     for k, v in elapsed_ms.items()}
            stats.update(frames_processed=count, processed_total=count, decoded_total=capture.decoded,
                         source_fps_nominal=capture.info.get("fps"), decoded_fps=capture.decoded / sec,
                         processed_fps=count / sec, end_to_end_fps=count / sec, fps=count / sec,
                         rolling_fps=(len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None,
                         elapsed_sec=sec, detections=detections, encoded_fps=encoded / sec, encoded_total=encoded,
                         inference_capacity_fps=1000 / stats["inference_mean_ms"] if stats.get("inference_mean_ms") else None,
                         capture_mean_ms=capture.decode_ms / max(1, capture.decoded),
                         queue_age_p95_ms=float(np.percentile(ages, 95)) if ages else None,
                         dropped_inference_total=capture.dropped, dropped_evidence_total=rules.dropped + dropped,
                         evidence_cache_bytes=cache.nbytes, evidence_cache_frames=len(cache.history),
                         queue_depth=capture.frames.qsize(), source_epoch=capture.epoch,
                         reconnects=capture.reconnects, violation_events=rules.confirmed, clips=saved,
                          failed_clips=failures)
            stats.update(preview.metrics())
            overview = [
                {**event, "violation_frames": event["frames"], "violation_runs": 1, "lanes_used": event["lane"]}
                for event in events
            ]
            meta.update(video={**capture.info, "frames_processed": count}, metrics=stats,
                        events=list(events), summary=overview)
            _atomic_json(root / "meta.json", meta)
            write_progress(root, "tracking", 5 + 90 * count / max_frames if max_frames else 5,
                           f"Đã xử lý {count} khung hình · {count / sec:.1f} khung hình/giây", frame=count)
            if disk + positions.tell() + detail.tell() + summary.tell() > 2 << 30:
                raise PipelineError("Đã đạt giới hạn bằng chứng 2 GiB/phiên. Hãy lưu kết quả.")

        try:
            with capture:
                waited = time.perf_counter()
                for packet in capture.packets(check_stop):
                    if not count and youtube_format and packet.image.shape[:2] != (
                        youtube_format["height"], youtube_format["width"]
                    ):
                        raise PipelineError("Kích thước luồng YouTube khác với độ phân giải đã chọn.")
                    begin = time.perf_counter()
                    ages.append(1000 * (begin - packet.arrival))
                    elapsed_ms["capture_wait"] += 1000 * (begin - waited)
                    rows, timing = tracker(packet.image, packet.seq, packet.epoch, packet.pts)
                    elapsed_ms.update(timing)
                    before = time.perf_counter()
                    previous = (rules.confirmed, saved, failures)
                    collect()
                    rules.update(packet, rows)
                    marked = {key for key, state in rules.active.items() if state["event"]}
                    preview.update(packet.image, rows, marked)
                    writer.writerows(rows)
                    count += 1
                    detections += len(rows)
                    now = time.perf_counter()
                    elapsed_ms["rules"] += 1000 * (now - before)
                    times.append(now)
                    while times[0] < now - 5:
                        times.popleft()
                    if count == 1 or now - last_report >= 1 or previous != (rules.confirmed, saved, failures):
                        report()
                    if max_frames and count >= max_frames:
                        break
                    waited = time.perf_counter()
        finally:
            rules.close()
            collect(wait=True)
            report()
    if not count:
        raise PipelineError("Không đọc được khung hình từ camera")
    write_progress(root, "done", 100, "Hoàn tất")
    return meta
