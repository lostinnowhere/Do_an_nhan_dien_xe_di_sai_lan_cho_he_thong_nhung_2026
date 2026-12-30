import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from webapp.capture import LiveCapture, Packet, _buffered_packets
from webapp.config import ROOT, Settings
from webapp.inference import ClassVote, Tracker, in_lane_roi, lane_polygons, lane_roi
from webapp.live import FrameCache, LiveRules, run_live, youtube_lane_format
from webapp.main import create_app
from webapp.sources import SourceError

LANES = [
    {"name": "lane_1", "points": [[40, 0], [99, 0], [99, 99], [40, 99]]},
    {"name": "lane_2", "points": [[20, 0], [40, 0], [40, 99], [20, 99]]},
]


def test_cpu_thread_override_applies_after_device_setup():
    import torch

    previous = torch.get_num_threads()
    tracker = Tracker.__new__(Tracker)
    tracker.cpu_threads, tracker.info = 3, {}
    try:
        tracker._configure_cpu(SimpleNamespace(device=SimpleNamespace(type="cpu")))
        assert torch.get_num_threads() == tracker.info["cpu_threads"] == 3
        tracker.info = {}
        tracker._configure_cpu(SimpleNamespace(device=SimpleNamespace(type="cuda")))
        assert "cpu_threads" not in tracker.info
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("value,expected", [("", None), ("invalid", None), ("-2", None), ("6", 6), ("999", 64)])
def test_cpu_thread_setting_is_bounded(monkeypatch, value, expected):
    monkeypatch.setenv("WEB_CPU_THREADS", value)
    assert Settings.from_env().cpu_threads == expected


def test_vote_uses_raw_classes_and_resets_after_missing_frame():
    vote = ClassVote()
    def observe(frame, label):
        row = dict(frame=frame, track_id=1, class_name=label)
        vote.update([row])
        assert row["raw_class_name"] == label
        return row["class_name"]

    assert [observe(i, cls) for i, cls in enumerate(["car", "car", "bus", "bus"])] == [
        "car", "car", "car", "bus"
    ]
    assert observe(5, "car") == "car"


def test_roi_contains_both_polygons_and_clamps_padding():
    assert lane_roi(LANES, 100, 100, .05) == (15, 0, 100, 100)
    with pytest.raises(ValueError, match="ngoài khung"):
        lane_roi(LANES, 90, 100, .05)


def test_tracker_defaults_to_roi_crop_for_every_source(monkeypatch, tmp_path):
    from webapp import inference

    seen = {}
    backend = SimpleNamespace(device="cpu", format="onnx",
                              backend=SimpleNamespace(session=None))

    class FakeYOLO:
        def __init__(self, *args, **kwargs):
            self.predictor = SimpleNamespace(model=backend)

        def add_callback(self, *args):
            pass

        def track(self, image, **kwargs):
            seen["shape"] = image.shape
            return [SimpleNamespace(boxes=None, speed={})]

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    weights = tmp_path / "fake.pt"
    weights.write_bytes(b"fake")
    tracker = inference.Tracker(weights, "cpu", .2, 640, LANES)
    rows, _ = tracker(np.zeros((100, 100, 3), dtype=np.uint8), 1, 0, 0.)
    assert rows == []
    assert tracker.padding == .05
    assert tracker.info["roi"] == (15, 0, 100, 100)
    assert seen["shape"] == (100, 85, 3)
    assert Settings.from_env().roi_padding == .05


def test_tracker_drops_detections_outside_lane_roi(monkeypatch):
    inside = {"bottom_x": 50, "bottom_y": 50, "track_id": 1}
    outside = {"bottom_x": 10, "bottom_y": 50, "track_id": 2}
    polygons = lane_polygons(LANES)
    assert in_lane_roi(inside, polygons) and not in_lane_roi(outside, polygons)

    tracker = Tracker.__new__(Tracker)
    tracker.lanes, tracker.roi_polygons, tracker.padding = LANES, polygons, None
    tracker.size, tracker.bounds, tracker.epoch = (100, 100), (0, 0, 100, 100), 0
    tracker.vote, tracker.info, tracker.options, tracker.track_ms = None, {}, {}, 0
    tracker.model = SimpleNamespace(track=lambda *a, **k: [SimpleNamespace(speed={})])
    monkeypatch.setattr("webapp.inference.tracked_rows", lambda *a: [inside, outside])
    rows, _ = tracker(np.zeros((100, 100, 3), dtype=np.uint8), 1, 0, 0.)
    assert rows == [inside]


@pytest.fixture
def youtube_formats(monkeypatch):
    sizes = [(3840, 2160), (1920, 1080), (1280, 720), (854, 480), (640, 360), (426, 240)]
    formats = [
        dict(width=w, height=h, fps=30, format_id=str(h), protocol="m3u8_native",
             vcodec="avc1", url=f"https://example.invalid/{h}.m3u8")
        for w, h in sizes
    ]
    monkeypatch.setattr("webapp.sources._ytdlp", lambda: "yt-dlp")
    monkeypatch.setattr("webapp.sources._run", lambda command, timeout:
                        SimpleNamespace(returncode=0, stdout=json.dumps(formats)))
    return formats


@pytest.mark.parametrize("width,height,padding,imgsz,expected", [
    (1280, 720, 0, 640, 360),       # Full width, no need to fill the letterbox.
    (960, 200, 0, 640, 480),
    (320, 720, 0, 640, 720),        # The height alone reaches 640.
    (600, 320, 0, 640, 1080),
    (600, 320, .05, 640, 720),     # Padding is clipped at the top and left.
    (200, 100, 0, 640, 1080),      # No sufficient format within the capture limit.
    (640, 160, 0, (384, 320), 360),
])
def test_youtube_uses_smallest_stream_for_letterboxed_lanes(
    youtube_formats, width, height, padding, imgsz, expected
):
    lanes = [
        {"name": f"lane_{i+1}", "points": [[x, 0], [x+width/2, 0], [x, height]]}
        for i, x in enumerate((0, width/2))
    ]
    fmt = youtube_lane_format("https://youtu.be/example", lanes, (1280, 720), imgsz, padding)
    assert fmt["height"] == expected


def test_youtube_skips_unusable_formats_and_prefers_video_only(youtube_formats):
    fmt = youtube_formats[-2]
    youtube_formats[:] = [
        dict(fmt, vcodec="none"), dict(fmt, has_drm=True), dict(fmt, protocol="http_dash_segments"),
        dict(fmt, width=None), dict(fmt, acodec="mp4a"), dict(fmt, acodec="none"),
    ]
    selected = youtube_lane_format("https://youtu.be/example", LANES, (100, 100), 640, .05)
    assert selected["acodec"] == "none"
    del youtube_formats[-2:]
    with pytest.raises(SourceError):
        youtube_lane_format("https://youtu.be/example", LANES, (100, 100), 640, .05)


def test_youtube_job_scales_once_for_capture_and_inference(tmp_path, monkeypatch, youtube_formats):
    settings = Settings(ROOT, tmp_path, ROOT / "model.pt", ROOT / "sample.mp4",
                        ROOT / "samples/lanes.json", device="cpu")
    monkeypatch.setattr("webapp.pipeline.check_live_status", lambda *a, **kw: {"live": True})
    monkeypatch.setattr("webapp.main.probe_video", lambda *_: pytest.fail("Unexpected probe"))

    class FakeTracker:
        def __init__(self, weights, device, conf, imgsz, lanes, padding, class_vote, cpu_threads):
            self.info = {"lanes": lanes, "padding": padding}

        def __call__(self, *args):
            return [], {}

    def decode(capture, url):
        assert url == "https://example.invalid/360.m3u8"
        capture.decoded = 1
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        capture._offer(Packet(1, 0, 0, time.perf_counter(), image), 0)

    monkeypatch.setattr("webapp.live.Tracker", FakeTracker)
    monkeypatch.setattr(LiveCapture, "_decode_av", decode)
    app = create_app(settings, start_worker=False)
    lanes = [LANES[0], {"name": "lane_2", "points": [[0, 0], [40, 0], [40, 99], [0, 99]]}]
    with TestClient(app) as client:
        response = client.post("/api/jobs", data={
            "source": "https://youtu.be/example", "lanes_json": json.dumps(lanes),
            "lanes_width": 100, "lanes_height": 100,
        })
        assert response.status_code == 202
        job_id = response.json()["id"]
        app.state.manager._run(job_id)
        job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done", job["error"]
    assert job["settings"]["padding"] == .05
    saved = json.loads((tmp_path / job_id / "lanes.json").read_text())
    assert saved == job["settings"]["lanes"]
    assert saved[0]["points"][2] == [633.6, 356.4]
    assert "example.invalid" not in json.dumps(job)


def test_youtube_reconnect_refreshes_same_format(monkeypatch):
    selected = {"format_id": "232", "url": "https://example.invalid/first"}
    capture = LiveCapture("https://youtu.be/example", youtube_format=selected)
    urls = []

    def decode(url):
        urls.append(url)
        if len(urls) == 1:
            raise OSError("disconnected")

    def refresh(source, timeout, format_id):
        assert format_id == "232"
        return "https://example.invalid/refreshed"

    monkeypatch.setattr(capture, "_decode_av", decode)
    monkeypatch.setattr(capture.stop, "wait", lambda _: False)
    monkeypatch.setattr("webapp.capture.resolve_stream_url", refresh)
    monkeypatch.setattr("webapp.capture.open_capture", lambda _: SimpleNamespace(
        isOpened=lambda: False, release=lambda: None))
    capture._read()
    assert urls == [selected["url"], "https://example.invalid/refreshed"]
    assert capture.reconnects == 1 and capture.error is None


def test_live_violation_uses_media_time_and_ends_on_gap_or_epoch():
    events, clips, detail = [], [], []
    rule = LiveRules(LANES, 10, events.append, lambda e, s: clips.append((e, s)),
                     lambda e, r: detail.append((e["id"], r["frame"])))
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    def obs(seq, epoch, pts, y):
        rule.update(Packet(seq, epoch, pts, 0, image), [
            {"track_id": 17, "frame": seq, "class_name": "car", "bottom_x": 50, "bottom_y": y},
        ])

    obs(1, 0, 0.0, 90)
    obs(4, 0, 0.2, 73)
    obs(8, 0, 0.4, 55)
    assert len(events) == 1 and events[0]["evidence"] == "pending"
    assert [frame for _, frame in detail] == [1, 4, 8]
    obs(20, 0, 1.1, 40)
    assert clips[0][0]["last_frame"] == 8
    obs(21, 1, 0.0, 60)
    obs(22, 1, 0.3, 35)
    assert len(events) == 1
    obs(23, 1, 0.45, 24)
    assert len(events) == 2 and events[1]["id"] != events[0]["id"]


def test_live_direction_scales_with_decoded_height():
    events = []
    rules = LiveRules(LANES, 10, events.append, lambda *_: None, lambda *_: None)
    image = np.zeros((720, 100, 3), dtype=np.uint8)
    for seq, y in enumerate([90, 70, 50, 49]):
        rules.update(Packet(seq, 0, seq / 5, 0, image), [
            dict(track_id=1, frame=seq, class_name="car", bottom_x=50, bottom_y=y)
        ])
        assert len(events) == int(y < 50)
    rules.close()


def test_evidence_cache_rolls_at_duration_and_counts_pending_exports():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    cache = FrameCache(max_bytes=3 * image.nbytes)
    assert cache.add(Packet(1, 0, 0., 0, image))
    assert cache.add(Packet(2, 0, 59.9, 0, image.copy()))
    cache.refs.update([2, 2])  # Hai xe đang chờ xuất cùng một ảnh.
    assert cache.add(Packet(3, 0, 60., 0, image.copy()))
    assert set(cache.images) == {2, 3}
    assert cache.add(Packet(4, 0, 60.1, 0, image.copy()))
    assert cache.add(Packet(5, 0, 60.2, 0, image.copy()))
    assert set(cache.images) == {2, 4, 5}
    cache.clear()
    cache.release(2)
    assert cache.nbytes == image.nbytes
    cache.release(2)
    assert cache.nbytes == 0
    assert not cache.add(Packet(6, 0, 61., 0, np.zeros((40, 40, 3), dtype=np.uint8)))
    assert not cache.images


@pytest.mark.parametrize(("seconds", "saved"), [(60, 28), (1, 10)])
def test_shared_live_frames_export_for_all_vehicles(tmp_path, monkeypatch, seconds, saved):
    import av

    images = [np.full((100, 100, 3), seq, dtype=np.uint8) for seq in range(28)]

    def read(capture):
        for seq, image in enumerate(images):
            capture.frames.put(Packet(seq, 0, seq / 10, time.perf_counter(), image))
            capture.decoded += 1
        capture.done.set()

    def track(image, seq, epoch, pts):
        return [
            dict(frame=seq, pts_sec=pts, track_id=key, class_name="car", bottom_x=50,
                 bottom_y=90 - 2 * seq, x1=45, y1=20, x2=55, y2=30)
            for key in range(4)
        ], {}

    track.info = {}
    monkeypatch.setattr(LiveCapture, "_read", read)
    monkeypatch.setattr("webapp.live.Tracker", lambda *_: track)
    meta = run_live(tmp_path, "unused", LANES, weights=None, device="cpu", conf=.2,
                    imgsz=640, roi_padding=None, min_frames=10, max_frames=0,
                    check_stop=lambda: None, evidence_cache_sec=seconds, evidence_cache_mib=1)
    metrics = meta["metrics"]
    assert metrics["clips"] == 4
    assert metrics["encoded_total"] == 4 * saved
    assert metrics["dropped_evidence_total"] == 4 * (28 - saved)
    assert metrics["evidence_cache_bytes"] == 0
    for event in meta["events"]:
        assert event["incomplete"] == (saved < 28)
        with av.open(str(tmp_path / "clips" / event["clip"])) as video:
            assert sum(1 for _ in video.decode(video=0)) == saved
    assert all(np.all(image == seq) for seq, image in enumerate(images))


def _car(seq, key=1, y=60, x=50):
    return dict(frame=seq, track_id=key, class_name="car", bottom_x=x, bottom_y=y)


def test_shared_frames_survive_history_eviction_during_export():
    cache = FrameCache(max_bytes=34 * 100 * 100 * 3)
    clips = {}

    def finish(event, samples):
        frames = [row["frame"] for row, _ in samples]
        clips[event["track_id"]] = frames
        cache.refs.update(frames)  # Bộ mã hóa vẫn đang giữ ảnh.

    rules = LiveRules(LANES, 10, lambda e: None, finish, lambda e, r: None, cache=cache)
    for i in range(35):
        image = np.full((100, 100, 3), i, dtype=np.uint8)
        rules.update(Packet(i, 0, i / 30, 0, image), [
            _car(i, 1, 90 - i, 50 if i < 33 else 30), _car(i, 2, 90 - i),
        ])
        assert cache.nbytes <= cache.max_bytes
    rules.close()
    assert clips[1] == list(range(33))
    assert set(clips[1]).issubset(clips[2])
    assert len(clips[2]) == 34 and rules.dropped == 1
    for frames in clips.values():
        for seq in frames:
            cache.release(seq)
    assert not cache.refs and not cache.images and cache.nbytes == 0


def test_gap_wait_does_not_shorten_live_clip():
    clips = []
    cache = FrameCache(seconds=1)
    rules = LiveRules(LANES, 10, lambda e: None, lambda e, s: clips.append(s),
                      lambda e, r: None, cache=cache)
    for i in range(16):
        rows = [_car(i, y=90 - 4 * i)] if i < 10 else []
        rules.update(Packet(i, 0, i / 10, 0, np.zeros((10, 10, 3), np.uint8)), rows)
    assert [row["frame"] for row, _ in clips[0]] == list(range(10))
    assert not rules.dropped
    rules.close()
    assert cache.nbytes == 0


def _run_mock_live(tmp_path, monkeypatch, track, encode, count, fps):
    def packets(self, check_stop):
        for seq in range(count):
            yield Packet(seq, 0, seq / fps, time.perf_counter(), np.zeros((10, 10, 3), np.uint8))

    track.info = {}
    monkeypatch.setattr(LiveCapture, "_read", lambda self: None)
    monkeypatch.setattr(LiveCapture, "packets", packets)
    monkeypatch.setattr("webapp.live.Tracker", lambda *_: track)
    monkeypatch.setattr("webapp.live.encode_clip", encode)
    return run_live(tmp_path, "unused", LANES, weights=None, device="cpu", conf=.2,
                    imgsz=640, roi_padding=None, min_frames=10, max_frames=0,
                    check_stop=lambda: None)


@pytest.mark.parametrize("count", [602, 3200])
def test_late_confirmation_writes_complete_detail_csv(tmp_path, monkeypatch, count):
    def track(image, seq, epoch, pts):
        return [_car(seq, y=90 if seq < count - 3 else 60), _car(seq, 2)], {}

    def encode(root, lanes, event, samples):
        return dict(encoded=len(samples), encode_ms=1, bytes=1, evidence="ready")

    meta = _run_mock_live(tmp_path, monkeypatch, track, encode, count, 30)
    with (tmp_path / "traffic_violations_detail.csv").open() as f:
        detail = list(csv.DictReader(f))
    assert [int(row["frame"]) for row in detail] == list(range(count))
    assert {row["track_id"] for row in detail} == {"1"}
    assert meta["metrics"]["encoded_total"] == min(count, 60 * 30)
    assert meta["metrics"]["dropped_evidence_total"] == max(0, count - 60 * 30)
    assert meta["metrics"]["evidence_cache_bytes"] == 0


def test_slow_encoder_does_not_stall_tracking(tmp_path, monkeypatch):
    tracked_next = threading.Event()

    def track(image, seq, epoch, pts):
        if seq == 4:
            tracked_next.set()
        return [_car(seq, key, 90 - 15 * seq, 50 if seq < 3 else 30) for key in range(35)], {}

    def encode(root, lanes, event, samples):
        if event["event"] == 1:
            assert tracked_next.wait(2)
        return dict(encoded=len(samples), encode_ms=1, bytes=1, evidence="ready")

    meta = _run_mock_live(tmp_path, monkeypatch, track, encode, 5, 5)
    assert meta["metrics"]["clips"] == 35
    assert meta["metrics"]["encoded_total"] == 105
    assert meta["metrics"]["evidence_cache_bytes"] == 0


def test_capture_bounds_overflow_and_discards_old_epoch(monkeypatch):
    monkeypatch.setattr("webapp.capture.time.perf_counter", lambda: 1.)
    capture = LiveCapture("unused")
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    for seq in range(7):
        capture._offer(Packet(seq, 0, seq / 30, 1., image), wait=0)
    assert capture.frames.qsize() == 4
    assert capture.dropped == 3
    capture._reset()
    assert capture.epoch == 1 and capture.dropped == 7
    capture._offer(Packet(7, 1, 0., 0., image), wait=0)
    capture._offer(Packet(8, 1, .1, 1., image), wait=0)
    capture.done.set()
    assert [p.seq for p in capture.packets(lambda: None)] == [8]
    assert capture.dropped == 8


def test_buffer_primes_four_media_seconds_and_drains_in_order():
    stalled, resume = threading.Event(), threading.Event()

    def burst():
        for i in range(150):
            if i == 119:
                stalled.set()
                assert resume.wait(2)
            yield SimpleNamespace(seq=i, duration=3000, time_base=Fraction(1, 90000), size=500)

    # Tốc độ danh nghĩa sai: thời lượng gói vẫn phải quyết định lúc phát.
    with closing(_buffered_packets(burst(), 25, threading.Event())) as packets:
        with ThreadPoolExecutor(1) as consumer:
            first = consumer.submit(next, packets)
            assert stalled.wait(2)
            assert not first.done()
            resume.set()
            assert first.result(timeout=2).seq == 0
        assert [p.seq for p in packets] == list(range(1, 150))


@pytest.mark.parametrize(("size", "capacity"), [(100, 100), (1 << 20, 32)])
def test_buffer_stops_at_duration_or_byte_limit_without_timestamps(size, capacity):
    stop = threading.Event()
    fetched = []

    def source():
        for i in range(500):
            fetched.append(i)
            yield SimpleNamespace(duration=None, time_base=None, size=size)

    with closing(_buffered_packets(source(), 25, stop)) as packets:
        next(packets)
        assert capacity <= len(fetched) <= capacity + 1
        stop.set()
        assert list(packets) == []


def test_buffered_capture_can_stop_while_waiting_for_inference():
    capture = LiveCapture("https://youtu.be/example")
    capture.buffered = True
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    for i in range(4):
        capture._offer(Packet(i, 0, i / 30, 1., image), 0)
    with ThreadPoolExecutor(1) as worker:
        blocked = worker.submit(capture._offer, Packet(4, 0, 4 / 30, 1., image), 0)
        capture.stop.set()
        blocked.result(timeout=1)
    assert capture.dropped == 0
    assert capture.frames.get_nowait().seq == 0


def test_buffer_propagates_reader_error_after_delivering_tail():
    def source():
        yield SimpleNamespace(duration=1, time_base=Fraction(1, 30), size=200)
        raise OSError("network timeout")

    packets = _buffered_packets(source(), 30, threading.Event())
    assert next(packets).size == 200
    with pytest.raises(OSError, match="network timeout"):
        next(packets)


def test_buffered_frames_follow_pts_and_rebase_after_stall(monkeypatch):
    capture = LiveCapture("https://youtu.be/example")
    capture.buffered = True
    clock = [10.]
    monkeypatch.setattr("webapp.capture.time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(capture.stop, "wait", lambda sec: clock.__setitem__(0, clock[0] + sec))
    image = np.zeros((16, 16, 3), dtype=np.uint8)

    def frames():
        for pts in (9000, 9040, 9080, 9120):
            if pts == 9080:
                clock[0] += 2
            yield SimpleNamespace(pts=pts, time_base=Fraction(1, 1000), to_ndarray=lambda format: image)

    capture._decode_frames(frames(), 25)
    capture.done.set()
    delivered = list(capture.packets(lambda: None))
    assert [p.pts for p in delivered] == pytest.approx([9., 9.04, 9.08, 9.12])
    assert [p.arrival for p in delivered] == pytest.approx([10., 10.04, 12.04, 12.08])
    assert capture.dropped == 0


def test_buffered_reconnect_skips_overlap_but_accepts_clock_restart(monkeypatch):
    capture = LiveCapture("https://youtu.be/example")
    capture.buffered = True
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    delivered = []
    monkeypatch.setattr(capture, "_offer", lambda packet, wait: delivered.append(packet.pts))
    monkeypatch.setattr(capture.stop, "wait", lambda sec: False)

    for timestamps in ([100, 101, 102], [101, 102, 103], [100, 101, 102, 103, 104], [0, 1]):
        frames = (SimpleNamespace(pts=pts, time_base=Fraction(1, 25), to_ndarray=lambda format: image)
                  for pts in timestamps)
        capture._decode_frames(frames, 25)
        capture._reset()
    assert delivered == pytest.approx([4, 4.04, 4.08, 4.12, 4.16, 0, .04])
