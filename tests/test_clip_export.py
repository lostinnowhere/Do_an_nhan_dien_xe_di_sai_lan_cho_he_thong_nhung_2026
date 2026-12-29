import cv2
import numpy as np
import pandas as pd
import pytest

from webapp.pipeline import JobCancelled, _save_clips


def _video(path, frames=30, size=(64, 64)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    assert writer.isOpened()
    for index in range(frames):
        frame = np.full((size[1], size[0], 3), (index * 7) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _row(frame, track_id, run_id=1, x=10):
    return {
        "frame": frame,
        "track_id": track_id,
        "class_name": "car" if track_id == 1 else "motorbike",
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
    }


def _frames(path):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    return count


def test_save_clips_single_pass_handles_overlapping_events(tmp_path):
    video = tmp_path / "input.mp4"
    _video(video)

    rows = [_row(frame, 1) for frame in range(5, 10)]
    rows += [_row(frame, 2, x=30) for frame in range(7, 13)]
    detail = pd.DataFrame(rows)

    lanes = [{"name": "lane_1", "points": [[0, 0], [63, 0], [63, 63], [0, 63]]}]
    events = _save_clips(video, detail, lanes, tmp_path, fps=10.0)

    assert [event["clip"] for event in events] == [
        "id_1_car_wrong_lane_event1.mp4",
        "id_2_motorbike_wrong_lane_event1.mp4",
    ]
    clips = tmp_path / "clips"
    assert _frames(clips / events[0]["clip"]) == 5
    assert _frames(clips / events[1]["clip"]) == 6
    assert len(list((tmp_path / "thumbs").glob("*.jpg"))) == 2


def test_save_clips_reports_partial_and_missing_evidence(tmp_path):
    video = tmp_path / "input.mp4"
    _video(video, frames=7)
    rows = [_row(frame, 1) for frame in range(5, 10)]
    rows += [_row(frame, 2) for frame in range(12, 17)]
    pushed = []
    partial, missing = _save_clips(video, pd.DataFrame(rows), [], tmp_path, 10, on_event=pushed.append)
    assert pushed == [partial, missing]
    assert partial["incomplete"] and partial["evidence"] == "partial"
    assert partial["encoded"] == _frames(tmp_path / "clips" / partial["clip"]) == 3
    assert missing["incomplete"] and missing["evidence"] == "failed"
    assert missing["encoded"] == 0 and missing["clip"] is None


def test_save_clips_stops_when_cancelled(tmp_path):
    video = tmp_path / "input.mp4"
    _video(video)
    detail = pd.DataFrame([_row(frame, 1) for frame in range(5, 10)])
    lanes = [{"name": "lane_1", "points": [[0, 0], [63, 0], [63, 63], [0, 63]]}]

    with pytest.raises(JobCancelled):
        _save_clips(
            video, detail, lanes, tmp_path, 10.0, should_stop=lambda: True
        )

    assert not list((tmp_path / "clips").glob("*.mp4"))
