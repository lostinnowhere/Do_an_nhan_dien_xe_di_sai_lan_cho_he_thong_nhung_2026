"""Một lần suy luận cho cả hai làn; đầu ra luôn theo tọa độ điểm ảnh của khung hình gốc."""

import hashlib
import math
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ROI_PADDING = 0.05


def lane_polygons(lanes):
    return [np.asarray(lane["points"], dtype=np.float32) for lane in lanes]


def in_lane_roi(row, polygons):
    point = (float(row["bottom_x"]), float(row["bottom_y"]))
    return any(cv2.pointPolygonTest(polygon, point, False) >= 0 for polygon in polygons)


def lane_roi(lanes, width: int, height: int, padding: float) -> tuple[int, int, int, int]:
    """Hộp nửa mở [x0:x1, y0:y1] bao hai đa giác làn đã hiệu chỉnh."""
    if not 0 <= padding <= .5 or len(lanes) != 2:
        raise ValueError("Vùng quan tâm (ROI) cần đúng hai làn và độ đệm trong [0, 0.5]")
    points = np.concatenate([np.asarray(lane["points"], dtype=float) for lane in lanes])
    if not np.isfinite(points).all() or (points < 0).any() or (points >= [width, height]).any():
        raise ValueError("Tọa độ làn nằm ngoài khung hình. Hãy hiệu chỉnh lại làn.")
    px, py = math.ceil(width * padding), math.ceil(height * padding)
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    return (max(0, math.floor(left) - px), max(0, math.floor(top) - py),
            min(width, math.ceil(right) + px + 1), min(height, math.ceil(bottom) + py + 1))


def tracked_rows(result, frame_id, offset, epoch, pts):
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    rows = []
    dx, dy = offset
    for x1, y1, x2, y2, track, score, cls in boxes.data.cpu().tolist():
        x1, x2, y1, y2 = x1 + dx, x2 + dx, y1 + dy, y2 + dy
        rows.append({
            "frame": frame_id, "pts_sec": pts, "source_epoch": epoch,
            "track_id": (epoch << 32) + int(track), "class_name": result.names[int(cls)],
            "confidence": score, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "center_x": (x1 + x2) / 2, "center_y": (y1 + y2) / 2,
            "bottom_x": (x1 + x2) / 2, "bottom_y": y2,
        })
    return rows


class ClassVote:
    """Bỏ phiếu trên ba nhãn gốc liên tiếp của cùng một xe."""

    def __init__(self):
        self.previous = {}

    def update(self, rows):
        current = {}
        for row in rows:
            key = row["track_id"]  # Bao gồm mã lần kết nối.
            frame = row["frame"]
            raw = row["raw_class_name"] = row["class_name"]
            last, older, recent = self.previous.get(key, (None, None, None))
            if last != frame - 1:
                recent = None
            elif recent is not None and recent == older:
                row["class_name"] = recent
            current[key] = (frame, recent, raw)
        self.previous = current


class Tracker:
    """Mỗi nguồn dùng một mô hình và một trạng thái ByteTrack riêng."""

    def __init__(self, weights: Path, device, conf, imgsz, lanes, padding=None, class_vote=False, cpu_threads=None):
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        self.lanes = lanes
        self.padding = DEFAULT_ROI_PADDING if padding is None else padding
        self.roi_polygons = lane_polygons(lanes)
        self.cpu_threads = cpu_threads
        self.vote = ClassVote() if class_vote else None
        hw = [imgsz, imgsz] if isinstance(imgsz, int) else list(imgsz)
        if (not isinstance(imgsz, int) or weights.suffix == ".onnx") and (
            len(hw) != 2 or any(n < 32 or n % 32 for n in hw)
        ):
            raise ValueError("Chiều cao và chiều rộng phải là bội số dương của 32")
        self.size = self.bounds = self.epoch = None
        self.info = {"model": weights.name, "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                     "conf": conf, "iou": .5, "tracker": "bytetrack.yaml", "stride": 1,
                     "class_vote": class_vote}
        self.options = {"conf": conf, "imgsz": imgsz, "device": device, "iou": .5,
                        "tracker": "bytetrack.yaml", "persist": True, "verbose": False,
                        "rect": isinstance(imgsz, int)}
        self.track_start = 0
        self.track_ms = 0
        self.model.add_callback("on_predict_start", self._configure_cpu)
        self.model.add_callback("on_predict_postprocess_end", self._start_tracker)
        if weights.suffix == ".onnx":
            import onnx

            graph = onnx.load(weights, load_external_data=False).graph
            dims = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
            if len(dims) != 4 or any(d and d != n for d, n in zip(dims, [1, 3, *hw])):
                raise ValueError(f"Kích thước tensor ONNX {dims} không khớp chiều cao × chiều rộng yêu cầu {hw}")
            self.info["tensor"] = [1, 3, *hw]
            self.info["conv_integer"] = sum(n.op_type == "ConvInteger" for n in graph.node)
            self.info["qdq"] = sum(n.op_type == "QuantizeLinear" for n in graph.node)
            self.options["rect"] = False

    def _shape(self, module, args):
        self.info["tensor"] = list(args[0].shape)

    def _configure_cpu(self, predictor):
        if predictor.device.type == "cpu" and "cpu_threads" not in self.info:
            import torch

            # Apply after Ultralytics selects the device and resets its CPU pool.
            if self.cpu_threads is not None:
                torch.set_num_threads(self.cpu_threads)
            self.info["cpu_threads"] = torch.get_num_threads()

    def _start_tracker(self, predictor):
        self.track_start = time.perf_counter()

    def _end_tracker(self, predictor):
        self.track_ms = (time.perf_counter() - self.track_start) * 1000

    def __call__(self, frame, frame_id, epoch, pts):
        h, w = frame.shape[:2]
        first = self.size is None
        if first:
            self.size = (w, h)
            self.bounds = lane_roi(self.lanes, w, h, self.padding)
            self.info.update(roi=self.bounds, padding=self.padding, decoded_wh=self.size)
        elif self.size != (w, h):
            raise ValueError("Kích thước video thay đổi. Cần hiệu chỉnh lại làn.")
        elif self.epoch != epoch:
            for tracker in self.model.predictor.trackers:
                tracker.reset()
        self.epoch = epoch
        x, y, right, bottom = self.bounds
        crop = frame[y:bottom, x:right]
        result = self.model.track(crop, **self.options)[0]
        if first:
            # Ultralytics đăng ký ByteTrack ở lần gọi đầu. Đặt mốc kết thúc sau hàm gọi lại đó.
            self.model.add_callback("on_predict_postprocess_end", self._end_tracker)
            backend = self.model.predictor.model
            self.info.update(device=str(backend.device), backend=backend.format)
            if backend.format == "pt":
                h, w, c = self.model.predictor.pre_transform([crop])[0].shape
                self.info["tensor"] = [1, c, h, w]
                backend.register_forward_pre_hook(self._shape)
            session = getattr(getattr(backend, "backend", backend), "session", None)
            if session is not None:
                self.info["providers"] = session.get_providers()
                self.info["threads"] = session.get_session_options().intra_op_num_threads
        rows = tracked_rows(result, frame_id, (x, y), epoch, pts)
        rows = [row for row in rows if in_lane_roi(row, self.roi_polygons)]
        if self.vote:
            self.vote.update(rows)
        return rows, {
            **result.speed, "tracking": self.track_ms,
        }
