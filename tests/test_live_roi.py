import numpy as np
import pytest

from webapp.capture import LiveCapture, Packet
from webapp.inference import lane_roi
from webapp.live import LiveRules

LANES = [
    {"name": "lane_1", "points": [[40, 0], [99, 0], [99, 99], [40, 99]]},
    {"name": "lane_2", "points": [[20, 0], [40, 0], [40, 99], [20, 99]]},
]


def test_roi_contains_both_polygons_and_clamps_padding():
    assert lane_roi(LANES, 100, 100, .05) == (15, 0, 100, 100)
    with pytest.raises(ValueError, match="ngoài khung"):
        lane_roi(LANES, 90, 100, .05)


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
