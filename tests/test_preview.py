from threading import Event

import cv2
import numpy as np

from webapp.preview import Preview, render_preview


def test_preview_scales_and_marks_without_changing_evidence():
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rows = [{"track_id": 1, "class_name": "car", "x1": 200, "y1": 200, "x2": 400, "y2": 400}]
    jpeg = render_preview(image, [], rows, {1})
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (540, 960)
    assert decoded[150, 100, 2] > 150 and decoded[150, 100, 1] < 120
    assert not image.any()


def test_preview_labels_use_solid_state_color():
    image = np.full((240, 640, 3), 90, dtype=np.uint8)
    rows = [
        {"track_id": 1, "class_name": "car", "x1": 40, "y1": 90, "x2": 160, "y2": 170},
        {"track_id": 2, "class_name": "bus", "x1": 360, "y1": 90, "x2": 480, "y2": 170},
    ]
    decoded = cv2.imdecode(np.frombuffer(render_preview(image, [], rows, {2}), np.uint8), cv2.IMREAD_COLOR)
    green = decoded[55:88, 35:190].astype(int)
    red = decoded[55:88, 355:510].astype(int)
    assert ((green[:, :, 1] > 160) & (green[:, :, 1] - green[:, :, 2] > 60)).sum() > 60
    assert ((red[:, :, 2] > 180) & (red[:, :, 2] - red[:, :, 1] > 100)).sum() > 60


def test_slow_preview_keeps_only_latest_frame_without_blocking_detection(monkeypatch):
    started, resume, latest = Event(), Event(), Event()
    rendered, published = [], []

    def render(image, lanes, rows, marked):
        value = image[0, 0, 0]
        rendered.append(value)
        if value == 0:
            started.set()
            assert resume.wait(3)
        else:
            assert value == 99 and rows[0]["class_name"] == "car" and marked == {1}
            latest.set()
        return bytes([value])

    monkeypatch.setattr("webapp.preview.render_preview", render)
    with Preview([], published.append) as preview:
        preview.update(np.zeros((10, 10, 3), np.uint8), [], set())
        assert started.wait(2)
        try:
            for index in range(1, 100):
                rows = [{"track_id": 1, "class_name": "car"}]
                marked = {1}
                preview.update(np.full((10, 10, 3), index, np.uint8), rows, marked)
                rows[0]["class_name"] = "bus"
                marked.clear()
            assert rendered == [0]
        finally:
            resume.set()
        assert latest.wait(2)
    assert published == [b"\0", b"\x63"]
    assert not preview.thread.is_alive()
    assert preview.pending is None


def test_disabled_preview_starts_no_worker():
    with Preview([], None) as preview:
        preview.update(None, [], set())
    assert preview.thread is None
