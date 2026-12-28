"""Đệm video nén trước khi giải mã và phát từng khung theo thời gian của nguồn."""

import math
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass

import av
import cv2
import numpy as np

from .sources import SourceError, is_media_url, is_youtube_url, resolve_stream_url

BUFFER_SEC = 4.0
MAX_BUFFER_BYTES = 32 * 1024 * 1024


def _buffered_packets(packets, rate, stop):
    """Đọc trước bốn giây theo thời lượng gói nén, nạp lại khi đệm cạn."""
    pending = deque()
    changed = threading.Condition()
    seconds = size = 0
    finished = closing_reader = False

    def full():
        return seconds >= BUFFER_SEC - 1e-6 or size >= MAX_BUFFER_BYTES or len(pending) >= 1024

    def read():
        nonlocal seconds, size, finished
        try:
            source = iter(packets)
            while True:
                with changed:
                    while full() and not closing_reader and not stop.is_set():
                        changed.wait(.1)
                    if closing_reader or stop.is_set():
                        return
                packet = next(source, None)
                if packet is None:
                    return
                duration = (float(packet.duration * packet.time_base)
                            if packet.duration and packet.time_base else 0)
                if duration <= 0 and packet.size:
                    duration = 1 / (rate or 30)
                with changed:
                    pending.append((packet, duration))
                    seconds += duration
                    size += packet.size
                    changed.notify()
        finally:
            with changed:
                finished = True
                changed.notify()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="lane-hls") as pool:
        reader = pool.submit(read)
        priming = True
        try:
            while not stop.is_set():
                with changed:
                    if priming or not pending:
                        while not full() and not finished and not stop.is_set():
                            changed.wait(.1)
                        priming = False
                    if stop.is_set() or not pending:
                        break
                    packet, duration = pending.popleft()
                    seconds -= duration
                    size -= packet.size
                    changed.notify()
                yield packet
            if finished:
                reader.result()
        finally:
            with changed:
                closing_reader = True
                changed.notify()


def open_capture(source):
    if not is_media_url(str(source)):
        return cv2.VideoCapture(str(source))
    # Đợt HLS quan sát được cách nhau tới 5 giây. Thời gian chờ 2 giây gây ngắt giả.
    return cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000,
    ])


@dataclass
class Packet:
    seq: int
    epoch: int
    pts: float
    arrival: float
    image: np.ndarray


class LiveCapture:
    def __init__(self, source, *, paced=False, youtube_format=None):
        self.source = source
        self.youtube_format = youtube_format
        self.buffered = False
        self._pts_range = None
        self.paced = paced  # phát lại tệp kiểm thử theo mốc thời gian hiển thị (PTS), không tạo khung hình
        self.frames = queue.Queue(maxsize=4)
        self.stop = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._read, name="lane-capture", daemon=True)
        self.decoded = self.dropped = self.reconnects = self.epoch = 0
        self.decode_ms = 0.
        self.error = None
        self.info = {}

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise SourceError("Bộ đọc camera không dừng đúng hạn")

    def _drop(self):
        try:
            self.frames.get_nowait()
            self.dropped += 1
        except queue.Empty:
            pass

    def _offer(self, packet, wait):
        if self.buffered:
            # Giữ ảnh khi mô hình khởi động hoặc tạm thời xử lý chậm.
            while not self.stop.is_set():
                try:
                    self.frames.put(packet, timeout=.1)
                    return
                except queue.Full:
                    continue
            return
        try:
            # HLS: cho bên xử lý tối đa một chu kỳ khung hình để giải phóng chỗ.
            self.frames.put(packet, timeout=wait)
        except queue.Full:
            self._drop()
            self.frames.put_nowait(packet)

    def _reset(self):
        self.epoch += 1
        while not self.frames.empty():
            self._drop()

    def _read(self):
        try:
            while not self.stop.is_set():
                try:
                    if self.youtube_format and not self.reconnects:
                        url = self.youtube_format["url"]
                    elif self.youtube_format:
                        # Làm mới URL có chữ ký nhưng giữ hệ tọa độ làn đã chọn.
                        url = resolve_stream_url(str(self.source), timeout=8,
                                                 format_id=self.youtube_format["format_id"])
                    else:
                        url = resolve_stream_url(str(self.source), timeout=8)
                    if self.stop.is_set():
                        return
                    if is_media_url(url):
                        try:
                            self._decode_av(url)
                            return
                        except (av.error.FFmpegError, OSError) as exc:
                            if self.stop.is_set():
                                return
                            if self.buffered:
                                raise SourceError("Không đọc được luồng đang phát") from exc
                    self.buffered = False
                    self.info["buffer_sec"] = 0
                    cap = open_capture(url)
                    try:
                        if cap.isOpened():
                            self._decode(cap, "m3u8" in url or "googlevideo" in url)
                    finally:
                        cap.release()
                except (cv2.error, SourceError):
                    pass
                if self.stop.is_set() or self.paced:
                    return
                if self.reconnects >= 3:
                    self.error = "Mất luồng sau 3 lần kết nối lại. Kiểm tra nguồn camera."
                    return
                self._reset()
                if self.stop.wait(2 ** self.reconnects):
                    return
                self.reconnects += 1
        except Exception as exc:  # noqa: BLE001 - không ghi URL có chữ ký vào nhật ký của phiên xử lý
            self.error = f"Lỗi đọc camera ({type(exc).__name__})"
        finally:
            self.done.set()

    def _decode_av(self, url):
        """Giải mã luồng mạng bằng PyAV; FFmpeg đi kèm OpenCV có thể từ chối kho chứng chỉ CA của hệ thống."""
        with av.open(url, timeout=(8, 8)) as container:
            stream = next((item for item in container.streams if item.type == "video"), None)
            if stream is None:
                raise SourceError("Nguồn không có video")
            rate = float(stream.average_rate) if stream.average_rate else None
            if not rate or not math.isfinite(rate) or rate <= 0 or rate >= 1000:
                rate = None
            codec = stream.codec_context.name or "unknown"
            self.info.update(
                fps=rate, codec=codec, backend="PyAV", timing="pts", is_live=True,
                frame_count=0, width=stream.width, height=stream.height,
            )
            self.buffered = not self.paced and (
                is_youtube_url(str(self.source)) or container.format.name == "hls"
            )
            self.info["buffer_sec"] = BUFFER_SEC if self.buffered else 0
            if not self.buffered:
                self._decode_frames(container.decode(stream), rate)
                return
            with closing(_buffered_packets(container.demux(stream), rate, self.stop)) as packets:
                self._decode_frames((frame for packet in packets for frame in packet.decode()), rate)
            if not self.stop.is_set():
                # HLS có thể báo hết dữ liệu sau thời gian chờ dù camera vẫn đang phát.
                raise SourceError("Luồng trực tiếp bị gián đoạn")

    def _decode_frames(self, frames, rate):
        last = start = None
        previous = self._pts_range
        for frame in frames:
            if self.stop.is_set():
                return
            arrival = time.perf_counter()
            pts = float(frame.pts * frame.time_base) if frame.pts is not None and frame.time_base else None
            if pts is None or not math.isfinite(pts) or pts < 0:
                if self.buffered:
                    pts = last + 1 / (rate or 30) if last is not None else 0.
                    self.info["timing"] = "estimated"
                else:
                    pts = arrival
                    self.info["timing"] = "arrival"
            elif self.buffered and last is None and previous and pts > 0 and previous[0] <= pts <= previous[1]:
                # Sau kết nối lại, danh sách HLS có thể bắt đầu giữa đoạn vừa xử lý.
                continue
            if last is not None and (pts < last or pts - last > .5):
                self._reset()
                previous = None
                last = start = None
            if self.buffered:
                if last is None:
                    first = previous[0] if previous and 0 < pts - previous[1] <= .5 else pts
                self._pts_range = (first, pts)
            image = frame.to_ndarray(format="bgr24")
            h, w = image.shape[:2]
            if w * h > 1920 * 1080:
                self.error = "Nguồn camera vượt giới hạn 1920×1080"
                self.stop.set()
                return
            self.info.update(width=w, height=h)
            if self.paced or self.buffered:
                # Sau khi chờ mạng, đặt lại đồng hồ để tránh đẩy dồn các khung hình.
                if start is None or (self.buffered and arrival - (start + pts) > .1):
                    start = arrival - pts
                if self.stop.wait(max(0, start + pts - time.perf_counter())):
                    return
                arrival = time.perf_counter()
            last = pts
            self.decoded += 1
            self._offer(Packet(self.decoded, self.epoch, pts, arrival, image),
                        min(.05, 1 / (rate or 30)))

    def _decode(self, cap, burst):
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and 0 < fps < 1000 else None
        code = int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xffffffff
        self.info.update(fps=fps, codec=code.to_bytes(4, "little").rstrip(b"\0").decode("ascii", "replace"),
                         backend=cap.getBackendName(), timing="pts", is_live=True, frame_count=0)
        last = start = None
        degraded = False
        while not self.stop.is_set():
            begin = time.perf_counter()
            ok, image = cap.read()
            arrival = time.perf_counter()
            if not ok or self.stop.is_set():
                return
            self.decode_ms += (arrival - begin) * 1000
            h, w = image.shape[:2]
            if w * h > 1920 * 1080:
                self.error = "Nguồn camera vượt giới hạn 1920×1080"
                self.stop.set()
                return
            self.info.update(width=w, height=h)
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not degraded and (not math.isfinite(pts) or pts < 0 or pts == last):
                degraded = True
                self.info["timing"] = "arrival"
                if last is not None:
                    self._reset()
            if degraded:
                pts = arrival
            elif last is not None and (pts < last or pts - last > .5):
                self._reset()
            if self.paced:
                if start is None:
                    start = arrival - pts
                if self.stop.wait(max(0, start + pts - arrival)):
                    return
                arrival = time.perf_counter()
            last = pts
            self.decoded += 1
            self._offer(Packet(self.decoded, self.epoch, pts, arrival, image),
                        min(.05, 1 / (fps or 30)) if burst else 0)

    def packets(self, check_stop):
        while True:
            check_stop()
            try:
                packet = self.frames.get(timeout=.1)
            except queue.Empty:
                if self.done.is_set():
                    if self.error:
                        raise SourceError(self.error)
                    break
                continue
            max_age = BUFFER_SEC if self.buffered else .5
            if packet.epoch != self.epoch or time.perf_counter() - packet.arrival > max_age:
                self.dropped += 1
                continue
            yield packet
