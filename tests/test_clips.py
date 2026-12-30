import json
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import pytest

from webapp.pipeline import JobCancelled, _save_clips
from webapp.recording import RecordedOutput

LANES = [{"name": "lane_1", "points": [[0, 0], [63, 0], [63, 63], [0, 63]]}]


@pytest.fixture
def synthetic_video(tmp_path):
    """Video 30 frame, 64x64, mỗi frame có màu khác nhau để dễ phân biệt."""
    path = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 64),
    )
    assert writer.isOpened(), "Không tạo được video tổng hợp"
    for index in range(30):
        frame = np.full((64, 64, 3), (index * 7) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _detail_row(frame, track_id, class_name, run_id=1, x=10):
    return {
        "frame": frame,
        "track_id": track_id,
        "class_name": class_name,
        "violation_type": "wrong_lane",
        "run_id": run_id,
        "x1": x,
        "y1": 10,
        "x2": x + 20,
        "y2": 30,
        "center_x": x + 10,
        "center_y": 20,
        "bottom_x": x + 10,
        "bottom_y": 30,
        "has_violation": True,
        "confirmed_violation": True,
    }


def _clip_frames(path):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"Không mở được clip: {path}"
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def test_one_clip_per_violation_run(tmp_path, synthetic_video):
    rows = []
    # Track 1: hai run riêng biệt -> hai clip
    for frame in range(2, 7):
        rows.append(_detail_row(frame, 1, "car", x=5))
    for frame in range(10, 15):
        rows.append(_detail_row(frame, 1, "car", run_id=2, x=5))
    # Track 2: một run
    for frame in range(20, 23):
        rows.append(_detail_row(frame, 2, "motorbike", x=25))

    events = _save_clips(
        synthetic_video,
        pd.DataFrame(rows),
        LANES,
        tmp_path,
        fps=10.0,
    )

    assert [event["clip"] for event in events] == [
        "id_1_car_wrong_lane_event1.mp4",
        "id_1_car_wrong_lane_event2.mp4",
        "id_2_motorbike_wrong_lane_event1.mp4",
    ]
    clips = tmp_path / "clips"
    first, second, third = (
        _clip_frames(clips / event["clip"]) for event in events
    )
    assert len(first) == 5
    assert len(second) == 5
    assert len(third) == 3

    # Frame đầu của clip phải có bbox đỏ.
    red = (
        (first[0][:, :, 2] > 150)
        & (first[0][:, :, 1] < 100)
        & (first[0][:, :, 0] < 100)
    )
    assert int(red.sum()) > 0

    # Mỗi clip có thumbnail riêng.
    thumbs = sorted((tmp_path / "thumbs").glob("*.jpg"))
    assert [path.name for path in thumbs] == [
        event["clip"].replace(".mp4", ".jpg")
        for event in sorted(events, key=lambda item: item["clip"])
    ]


def test_event_order_follows_time_when_class_changes(tmp_path, synthetic_video):
    rows = []
    for frame in range(2, 5):
        rows.append(_detail_row(frame, 1, "motorbike", run_id=1, x=5))
    for frame in range(6, 9):
        rows.append(_detail_row(frame, 1, "car", run_id=2, x=5))

    events = _save_clips(
        synthetic_video, pd.DataFrame(rows), LANES, tmp_path, fps=10.0
    )
    assert [event["clip"] for event in events] == [
        "id_1_motorbike_wrong_lane_event1.mp4",
        "id_1_car_wrong_lane_event2.mp4",
    ]


def test_events_are_pushed_live_and_overlapping(tmp_path, synthetic_video):
    rows = [_detail_row(frame, 1, "car", x=5) for frame in range(5, 10)]
    rows += [_detail_row(frame, 2, "motorbike", x=30) for frame in range(7, 13)]
    pushed = []
    events = _save_clips(
        synthetic_video,
        pd.DataFrame(rows),
        LANES,
        tmp_path,
        fps=10.0,
        on_event=pushed.append,
    )
    assert len(events) == 2
    # Track 1 kết thúc trước nên được đẩy trước track 2.
    assert [item["track_id"] for item in pushed] == [1, 2]


@pytest.mark.parametrize("export_error", [False, True])
def test_recorded_export_published_during_tracking(tmp_path, monkeypatch, export_error):
    if export_error:
        def fail(*args):
            raise OSError("Cannot write clip")
        monkeypatch.setattr("webapp.recording._publish_clip", fail)

    info = {"width": 64, "height": 64, "fps": 10, "frame_count": 30}
    image = np.zeros((64, 64, 3), np.uint8)
    with RecordedOutput(tmp_path, LANES, info, 3, 30, perf_counter(), None) as output:
        for frame in range(1, 5):
            rows = [_detail_row(frame, 2, "truck", x=35)]
            if frame <= 3:
                rows.append(_detail_row(frame, 1, "car", x=4))
            for row in rows:
                row["bottom_y"] = row["y2"] = 60 - frame * 4
            output.update(frame, image, rows)
        assert not image.any()  # Drawing one vehicle must not alter the next vehicle's input.
        output.exports[0][2].result(timeout=5)
        output.update(5, image, [])
        meta = json.loads((tmp_path / "meta.json").read_text())
        assert meta["metrics"]["frames_processed"] == 5
        first, second = meta["events"]
        assert second["evidence"] == "pending"
        if export_error:
            assert first["evidence"] == "failed" and first["clip"] is None
            assert meta["metrics"]["dropped_evidence_total"] == 3
        else:
            assert first["evidence"] == "ready"
            assert len(_clip_frames(tmp_path / "clips" / first["clip"])) == 3
        output.finish(lambda: None)
        assert output.clip_metrics()["violation_events"] == 2
        assert output.clip_metrics()["failed_clips" if export_error else "clips"] == 2


def test_save_clips_stops_when_cancelled(tmp_path, synthetic_video):
    rows = [_detail_row(frame, 1, "car") for frame in range(5, 10)]
    with pytest.raises(JobCancelled):
        _save_clips(
            synthetic_video,
            pd.DataFrame(rows),
            LANES,
            tmp_path,
            10.0,
            should_stop=lambda: True,
        )
    assert not list((tmp_path / "clips").glob("*.mp4"))
