"""One latest-frame renderer shared by recorded and streaming sources."""

from threading import Condition, Thread
from time import perf_counter

import cv2

PREVIEW_FPS = 30
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw_label(view, text, x, y, color):
    scale, thickness, pad = .43, 2, 3
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    height = text_h + baseline + 2 * pad
    left = max(0, min(x, view.shape[1] - text_w - 2 * pad))
    top = y - height - 2
    if top < 0:
        top = max(0, min(view.shape[0] - height, y + 2))
    cv2.rectangle(view, (left, top), (left + text_w + 2 * pad, top + height), (18, 20, 24), -1)
    cv2.putText(view, text, (left + pad, top + pad + text_h), FONT, scale, color, thickness, cv2.LINE_AA)


def render_preview(image, lanes, rows, marked):
    """Draw on a separate, bounded image so overlays never leak into evidence."""
    h, w = image.shape[:2]
    scale = min(1, 960 / max(w, h))
    view = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    for _, points in lanes:
        cv2.polylines(view, [(points * scale).round().astype("int32")], True, (255, 185, 40), 2, cv2.LINE_AA)
    for row in rows:
        x, y, right, bottom = (round(row[k] * scale) for k in ("x1", "y1", "x2", "y2"))
        color = (35, 70, 255) if row["track_id"] in marked else (95, 225, 80)
        cv2.rectangle(view, (x, y), (right, bottom), color, 2)
        _draw_label(view, f"#{row['track_id']} {row['class_name']}", x, y, color)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes() if ok else None


class Preview:
    def __init__(self, lanes, on_frame):
        self.lanes, self.on_frame = lanes, on_frame
        self.changed = Condition()
        self.pending = self.thread = None
        self.closed = False
        self.frames = self.render_sec = 0
        self.first = self.last = None

    def __enter__(self):
        if self.on_frame:
            self.thread = Thread(target=self._render, name="lane-preview", daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        with self.changed:
            self.closed = True
            self.pending = None
            self.changed.notify()
        if self.thread:
            self.thread.join()

    def update(self, image, rows, marked):
        if not self.on_frame:
            return
        with self.changed:
            if self.closed:
                return
            # At most one frame is waiting; render/HTTP speed never blocks inference.
            self.pending = image, [dict(row) for row in rows], set(marked)
            self.changed.notify()

    def _render(self):
        next_frame = 0.
        while True:
            with self.changed:
                while not self.closed:
                    delay = next_frame - perf_counter()
                    if self.pending is not None and delay <= 0:
                        image, rows, marked = self.pending
                        self.pending = None
                        break
                    self.changed.wait(timeout=max(0, delay) if self.pending is not None else None)
                if self.closed:
                    return
            started = perf_counter()
            jpeg = render_preview(image, self.lanes, rows, marked)
            if jpeg:
                self.on_frame(jpeg)
                self.last = perf_counter()
                self.first = self.last if self.first is None else self.first
                self.frames += 1
                self.render_sec += self.last - started
            next_frame = started + 1 / PREVIEW_FPS

    def metrics(self):
        return {
            "preview_frames": self.frames,
            "preview_fps": (self.frames - 1) / max(1e-6, self.last - self.first) if self.frames > 1 else 0,
            "preview_mean_ms": 1000 * self.render_sec / max(1, self.frames),
        }
