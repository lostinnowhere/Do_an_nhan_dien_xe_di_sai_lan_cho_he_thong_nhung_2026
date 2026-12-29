import pandas as pd

from webapp.pipeline import (
    assign_lane_names,
    confirm_violations,
    describe_violation,
    summarize_violations,
    validate_lanes,
    violation_label,
)

LANES = [
    {
        "name": "lane_1",
        "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
    },
    {
        "name": "lane_2",
        "points": [[100, 0], [200, 0], [200, 100], [100, 100]],
    },
]


def _add_track(rows, track_id, class_name, frames, x, y=100, step=-5):
    # y giảm theo frame để track di chuyển từ dưới lên (delta_y < -20).
    for frame in frames:
        y_value = y + step * (frame - min(frames))
        rows.append(
            {
                "frame": int(frame),
                "track_id": int(track_id),
                "class_name": class_name,
                "x1": float(x - 10),
                "y1": float(y_value - 20),
                "x2": float(x + 10),
                "y2": float(y_value),
                "center_x": float(x),
                "center_y": float(y_value - 10),
                "bottom_x": float(x),
                "bottom_y": float(y_value),
            }
        )


def _case_frame():
    rows = []

    # 1: car sai làn lane_1 (làn xe máy), 12 frame liên tiếp -> xác nhận
    _add_track(rows, 1, "car", range(1, 13), x=25)

    # 2: motorbike sai làn lane_2 (làn ô tô), 12 frame -> xác nhận
    _add_track(rows, 2, "motorbike", range(1, 13), x=125)

    # 3: 9 frame -> chưa đủ ngưỡng
    _add_track(rows, 3, "car", range(1, 10), x=25)

    # 4: 6 + 6 frame, có gap -> hai run ngắn, không xác nhận
    _add_track(rows, 4, "car", list(range(1, 7)) + list(range(8, 14)), x=25)

    # 5: ngoài polygon -> unknown, bỏ qua
    _add_track(rows, 5, "car", range(1, 13), x=300)

    # 6: class không có trong rule -> bỏ qua
    _add_track(rows, 6, "others", range(1, 13), x=25)

    # 7: motorbike đúng làn lane_1 -> không vi phạm
    _add_track(rows, 7, "motorbike", range(1, 13), x=25)

    # 8: car đúng làn lane_2 -> không vi phạm
    _add_track(rows, 8, "car", range(1, 13), x=125)

    # 9: đúng ngưỡng 10 frame -> xác nhận
    _add_track(rows, 9, "bicycle", range(1, 11), x=125)

    # 10: 2 đoạn sai làn, ở giữa đi đúng làn -> 2 run xác nhận
    _add_track(rows, 10, "car", range(1, 13), x=25)
    _add_track(rows, 10, "car", range(13, 21), x=125)
    _add_track(rows, 10, "car", range(21, 33), x=25)

    return pd.DataFrame(rows)


def test_violation_rules_and_consecutive_runs():
    lanes = validate_lanes(LANES)
    positions = assign_lane_names(_case_frame(), lanes)
    full = confirm_violations(positions, min_frames=10)
    detail = full[full["confirmed_violation"]].copy()
    summary = summarize_violations(detail)

    # Chỉ track 1, 2, 9, 10 đủ điều kiện
    assert summary["track_id"].tolist() == [1, 2, 9, 10]
    assert summary["violation_frames"].tolist() == [12, 12, 10, 24]
    assert summary["violation_runs"].tolist() == [1, 1, 1, 2]

    # 58 dòng = 12 + 12 + 10 + 24
    assert len(detail) == 58
    assert detail["confirmed_violation"].all()
    assert detail["run_id"].notna().all()
    assert set(detail["track_id"]) == {1, 2, 9, 10}
    assert set(detail["violation_type"]) == {"wrong_lane"}

    # track 10 có 2 run riêng, mỗi run 12 frame
    track_10_runs = detail[detail["track_id"] == 10].groupby("run_id").size().tolist()
    assert track_10_runs == [12, 12]

    # Track 4 bị tách run do gap; track 3 dưới ngưỡng
    assert 4 not in set(summary["track_id"])
    assert 3 not in set(summary["track_id"])

    # unknown và class ngoài rule không bị kết luận
    assert 5 not in set(summary["track_id"])
    assert 6 not in set(summary["track_id"])

    # đúng làn không vi phạm
    assert 7 not in set(summary["track_id"])
    assert 8 not in set(summary["track_id"])

    # label tiếng Việt theo loại xe
    row1 = summary[summary["track_id"] == 1].iloc[0]
    row2 = summary[summary["track_id"] == 2].iloc[0]
    assert row1["violation_label"] == "Ô tô đi vào làn xe máy (lane_1)"
    assert row2["violation_label"] == "Xe máy đi vào làn ô tô (lane_2)"
    assert row1["lanes_used"] == "lane_1"
    assert row2["lanes_used"] == "lane_2"


def test_violation_label_helpers():
    assert describe_violation("car", "lane_1") == "Ô tô đi vào làn xe máy (lane_1)"
    assert describe_violation("motorbike", "lane_2") == "Xe máy đi vào làn ô tô (lane_2)"
    assert describe_violation("car", "lane_3") == "Ô tô đi sai làn (lane_3)"
    assert violation_label("motorbike", "lane_1") == ""
    assert violation_label("car", "lane_1") == "Ô tô đi vào làn xe máy (lane_1)"
    assert violation_label("car", "lane_2") == ""
    assert describe_violation("bus", "lane_2", ["car"]) == "Xe buýt đi vào lane_2 không đúng loại xe"


def test_allowed_classes_from_lanes_override_default_rules():
    lanes = validate_lanes(
        [
            {
                "name": "lane_1",
                "points": [[-100, 0], [0, 0], [0, 100], [-100, 100]],
            },
            {
                "name": "lane_2",
                "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
                "allowed_classes": ["bus"],
            },
        ]
    )
    rows = []
    _add_track(rows, 1, "car", range(1, 12), x=50)
    _add_track(rows, 2, "bus", range(1, 12), x=50)
    positions = assign_lane_names(pd.DataFrame(rows), lanes)
    lane_rules = {lane["name"]: lane.get("allowed_classes") for lane in lanes}
    full = confirm_violations(positions, 10, lane_rules)
    summary = summarize_violations(full[full["confirmed_violation"]])

    assert summary["track_id"].tolist() == [1]
    label = full[full["confirmed_violation"]]["violation_label"].iloc[0]
    assert label == "Ô tô đi vào lane_2 không đúng loại xe"


def test_wrong_lane_requires_direction_up():
    lanes = validate_lanes(LANES)
    rows = []
    # Track 1: car sai lane_1 nhưng di chuyển từ trên xuống (y tăng) -> không tính.
    _add_track(rows, 1, "car", range(1, 13), x=25, y=50, step=5)
    positions = assign_lane_names(pd.DataFrame(rows), lanes)
    full = confirm_violations(positions, min_frames=10)
    summary = summarize_violations(full[full["confirmed_violation"]])
    assert summary.empty
    assert not full["confirmed_violation"].any()


def test_empty_detail_returns_empty_summary():
    empty = pd.DataFrame(
        columns=["frame", "track_id", "class_name", "lane_name", "bottom_x", "bottom_y"]
    )
    full = confirm_violations(empty, min_frames=10)
    summary = summarize_violations(full[full["confirmed_violation"]])
    assert summary.empty
    assert "violation_label" in summary.columns


def test_motion_must_occur_in_same_lane_run():
    rows = []
    _add_track(rows, 1, "car", range(1, 11), 25, step=0)
    _add_track(rows, 1, "car", [11], 125, y=50)
    _add_track(rows, 2, "car", range(1, 7), 25)
    _add_track(rows, 2, "car", range(7, 13), 125, y=70)
    positions = assign_lane_names(pd.DataFrame(rows), LANES)
    assert not confirm_violations(positions, 10).confirmed_violation.any()
    full = confirm_violations(positions, 10, {"lane_2": ["bus"]})
    assert not full.confirmed_violation.any()


def test_fractional_divider_and_scaled_motion():
    lanes = [
        {"name": "lane_1", "points": [[50.8, 0], [100, 0], [100, 100], [50.8, 100]]},
        {"name": "lane_2", "points": [[0, 0], [50.8, 0], [50.8, 100], [0, 100]]},
    ]
    rows = []
    _add_track(rows, 1, "motorbike", range(1, 12), 50.3, step=-4)
    positions = assign_lane_names(pd.DataFrame(rows), lanes)
    assert positions.lane_name.eq("lane_2").all()
    assert confirm_violations(positions, 10, frame_height=360).confirmed_violation.all()
    assert not confirm_violations(positions, 10, frame_height=720).confirmed_violation.any()
    positions.loc[10, "bottom_y"] -= 1
    assert confirm_violations(positions, 10, frame_height=720).confirmed_violation.all()
