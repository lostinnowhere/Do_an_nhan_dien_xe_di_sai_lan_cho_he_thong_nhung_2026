"""Một luồng đọc camera; FIFO ngắn để hấp thụ các đợt HLS và giới hạn trễ cục bộ."""

import math
import queue
import threading
import time
from dataclasses import dataclass

import av
import cv2
import numpy as np

from .sources import SourceError, is_media_url, resolve_stream_url


def open_capture(source):
    if not is_media_url(str(source)):
        return cv2.VideoCapture(str(source))
    # Đợt HLS quan sát được cách nhau tới 5 giây. Timeout 2 giây gây ngắt giả.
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
    def __init__(self, source, *, paced=False):
        self.source = source
        self.paced = paced  # phát lại file kiểm thử theo PTS, không tạo frame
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
        try:
            # HLS: cho bên xử lý tối đa một chu kỳ frame để giải phóng chỗ.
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
                    url = resolve_stream_url(str(self.source), timeout=8)
                    if self.stop.is_set():
                        return
                    if is_media_url(url):
                        try:
                            self._decode_av(url)
                            return
                        except (av.error.FFmpegError, OSError):
                            if self.stop.is_set():
                                return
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
        except Exception as exc:  # noqa: BLE001 - không chuyển URL có chữ ký vào log của job
            self.error = f"Lỗi đọc camera ({type(exc).__name__})"
        finally:
            self.done.set()

    def _decode_av(self, url):
        """Decode network streams with PyAV; OpenCV's bundled FFmpeg may reject system TLS CAs."""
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
            last = start = None
            degraded = False
            for frame in container.decode(stream):
                if self.stop.is_set():
                    return
                arrival = time.perf_counter()
                if frame.pts is None or frame.time_base is None:
                    pts = arrival
                    if not degraded:
                        degraded = True
                        self.info["timing"] = "arrival"
                        if last is not None:
                            self._reset()
                else:
                    pts = float(frame.pts * frame.time_base)
                    if not math.isfinite(pts) or pts < 0:
                        pts = arrival
                        degraded = True
                        self.info["timing"] = "arrival"
                    if last is not None and (pts < last or pts - last > .5):
                        self._reset()
                image = frame.to_ndarray(format="bgr24")
                h, w = image.shape[:2]
                if w * h > 1920 * 1080:
                    self.error = "Nguồn camera vượt giới hạn 1920×1080"
                    self.stop.set()
                    return
                self.info.update(width=w, height=h)
                if self.paced:
                    if start is None:
                        start = arrival - pts
                    if self.stop.wait(max(0, start + pts - arrival)):
                        return
                    arrival = time.perf_counter()
                last = pts
                self.decoded += 1
                self._offer(
                    Packet(self.decoded, self.epoch, pts, arrival, image),
                    min(.05, 1 / (rate or 30)),
                )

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
            if packet.epoch != self.epoch or time.perf_counter() - packet.arrival > .5:
                self.dropped += 1
                continue
            yield packet
