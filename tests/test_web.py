import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from webapp.config import ROOT, Settings
from webapp.main import create_app
from webapp.pipeline import (
    PipelineError,
    confirm_violations,
    is_stream_source,
    is_wrong_lane,
    lanes_from_trapezoid,
    scale_lanes,
    validate_lanes,
)
from webapp.preview import Preview


def _write_video(path, size=(320, 180), frames=12):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size
    )
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.full((size[1], size[0], 3), 80, dtype=np.uint8))
    writer.release()


@pytest.fixture
def settings(tmp_path):
    return Settings(
        root=ROOT,
        runs_dir=tmp_path / "runs",
        weights=ROOT / "models/yolo11n.pt",
        sample_video=ROOT / "samples/20221003-115037.mp4",
        default_lanes=ROOT / "samples/lanes.json",
    )


@pytest.fixture
def client(settings):
    app = create_app(settings, start_worker=False)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def preview_ready(monkeypatch):
    ready = Event()
    render = Preview._render

    def run(preview):
        publish = preview.on_frame

        def on_frame(jpeg):
            publish(jpeg)
            ready.set()

        preview.on_frame = on_frame
        render(preview)

    monkeypatch.setattr(Preview, "_render", run)
    return ready


def _dummy_runner(job_dir, job, _settings):
    (job_dir / "meta.json").write_text(
        json.dumps(
            {
                "metrics": {
                    "frames_processed": 12,
                    "tracks": 0,
                    "violation_tracks": 0,
                    "violation_frames": 0,
                    "violation_events": 0,
                    "clips": 0,
                },
                "summary": [],
                "events": [],
            }
        ),
        encoding="utf-8",
    )


def test_index_and_static_assets(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "<title>Phân tích video giao thông — Phát hiện xe đi sai làn</title>" in response.text
    assert "/static/style.css" in response.text
    assert "/static/app.js" in response.text
    assert 'id="lane-canvas"' in response.text
    assert 'id="lane-count"' not in response.text
    assert 'id="lane-stage"' in response.text
    assert 'id="confirm-lanes"' in response.text
    assert 'id="sample"' in response.text
    assert 'id="download-summary"' in response.text
    assert "summary-toggle" not in response.text
    assert response.text.index('class="summary-block"') < response.text.index('id="clips"')
    assert "/api/frames" not in response.text
    assert "lanes_file" not in response.text

    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/favicon.svg").status_code == 200
    sample = client.get("/api/sample-video", headers={"Range": "bytes=0-1023"})
    assert sample.status_code in {200, 206}
    assert sample.headers["content-type"].startswith("video/mp4")


def test_live_stats_use_cumulative_fps(client):
    app_js = client.get("/static/app.js")
    assert app_js.status_code == 200
    assert "metrics.end_to_end_fps ?? metrics.fps" in app_js.text
    assert "metrics.rolling_fps ?? metrics.end_to_end_fps" not in app_js.text


def test_youtube_player_stays_interactive_behind_lane_canvas(client):
    playwright = pytest.importorskip("playwright.sync_api")
    camera = {"label": "Camera", "url": "https://www.youtube.com/live/aaaaaaaaaaa"}
    job = {"id": "live", "source": "camera", "status": "running", "metrics": {
        "fps": 25, "decoded_fps": 30, "frames_processed": 965, "violation_events": 12,
        "clips": 12, "dropped_evidence_total": 41,
    }}

    def serve(route):
        url = urlsplit(route.request.url)
        if url.hostname == "www.youtube.com":
            # Bộ đếm trong iframe sẽ về 0 nếu trình phát bị tải lại.
            return route.fulfill(
                content_type="text/html", body='<button onclick="this.textContent++">0</button>'
            )
        if url.path == "/api/sources":
            return route.fulfill(json={"sources": [camera]})
        if url.path == "/api/live-status":
            return route.fulfill(json={"live": True})
        if url.path.startswith("/api/jobs"):
            if url.path.endswith("/cancel"):
                job["status"] = "cancelled"
            return route.fulfill(json=job)
        response = client.get(url.path)
        route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).is_file():
            pytest.skip("Cần cài Chromium của Playwright")
        browser = pw.chromium.launch(executable_path=pw.chromium.executable_path)
        page = browser.new_page(viewport={"width": 390, "height": 1200}, reduced_motion="reduce")
        page.route("**/*", serve)
        page.goto("https://testserver/")
        page.locator(".source-card .source-embed").click()
        player = page.locator("#lane-stage #lane-preview iframe")
        control = player.content_frame.locator("button")
        control.click()
        playwright.expect(control).to_have_text("1")
        frame = player.bounding_box()
        assert frame == page.locator("#lane-canvas").bounding_box()
        assert frame["x"] + frame["width"] <= page.viewport_size["width"]

        corner = page.locator("#lane-stage .lane-handle").first
        box = corner.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] - 20, box["y"] + 20)
        page.mouse.up()
        assert corner.bounding_box()["x"] < box["x"] - 20
        page.locator("#reset-trapezoid").click()
        page.locator("#confirm-lanes").click()
        stats = page.locator("#summary-stats")
        playwright.expect(stats.locator(".stat-value")).to_have_text(["12", "12", "25 FPS"])
        playwright.expect(stats.locator(".stat-warning")).to_have_text("Thiếu 41 khung hình")
        assert stats.evaluate("el => el.scrollWidth <= el.clientWidth")
        control.click()
        playwright.expect(control).to_have_text("2")
        page.locator("#stop-run").click()
        page.locator("#stop-run").wait_for(state="hidden")
        assert control.text_content() == "2"
        browser.close()


@pytest.mark.parametrize("recording, badge, live", [
    ("https://www.youtube.com/watch?v=FEWR7aFXfp4", "BẢN GHI", False),
    (None, "NGOẠI TUYẾN", False),
    (None, "ĐANG PHÁT TRỰC TIẾP", True),
])
def test_youtube_source_shows_annotated_preview(client, recording, badge, live):
    playwright = pytest.importorskip("playwright.sync_api")
    source = {
        "label": "Camera giám sát đường phố Nha Trang",
        "url": "https://youtu.be/FEWR7aFXfp4",
    }
    job = {
        "id": "offlinejob01",
        "source": "camera",
        "status": "running",
        "preview_url": "/api/jobs/offlinejob01/preview.mjpg",
        "downloads": {"summary": "/api/jobs/offlinejob01/summary.csv"},
        "video": {"is_live": live, "width": 640, "height": 360},
        "metrics": {"frames_processed": 12, "tracks": 1, "violation_events": 1, "clips": 0,
                    "decoded_fps": 30 if live else None, "preview_fps": 29.8},
        "summary": [],
        "events": [{"id": "track1", "track_id": 1, "label": "Ô tô", "provisional": not live, "evidence": "pending"}],
    }

    def serve(route):
        url = urlsplit(route.request.url)
        if url.hostname == "www.youtube.com":
            return route.fulfill(content_type="text/html", body="<html></html>")
        if url.path == "/api/config":
            config = client.get(url.path).json()
            config["reference_lanes"] = [{"name": "lane_2", "allowed_classes": ["bus"]}]
            return route.fulfill(json=config)
        if url.path == "/api/sources":
            return route.fulfill(json={"sources": [source]})
        if url.path == "/api/live-status":
            return route.fulfill(json={
                "live": live,
                "available_recording_url": recording,
            })
        if url.path == "/api/jobs" and route.request.method == "POST":
            return route.fulfill(json=job)
        if url.path == "/api/jobs/offlinejob01":
            return route.fulfill(json=job)
        if url.path == job["preview_url"]:
            ok, jpeg = cv2.imencode(".jpg", np.zeros((360, 640, 3), np.uint8))
            assert ok
            return route.fulfill(content_type="image/jpeg", body=jpeg.tobytes())
        response = client.get(url.path)
        route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=pw.chromium.executable_path)
        page = browser.new_page(viewport={"width": 390, "height": 1200}, reduced_motion="reduce")
        page.route("**/*", serve)
        page.goto("https://testserver/")
        card = page.locator(".source-card").first
        radio = card.locator('input[name="live-source"]')
        playwright.expect(radio).to_be_enabled()
        playwright.expect(card.locator(".live-badge")).to_have_text(badge)
        radio.check()
        playwright.expect(page.locator("#confirm-lanes")).to_be_enabled()
        page.locator("#max-frames").evaluate("el => { el.value = '25'; }")
        with page.expect_request(
            lambda req: urlsplit(req.url).path == "/api/jobs" and req.method == "POST"
        ) as request_info:
            page.locator("#confirm-lanes").click()
        body = request_info.value.post_data or ""
        assert "https://youtu.be/FEWR7aFXfp4" in body
        assert '"allowed_classes":["bus"]' in body
        assert 'name="max_frames"' in body
        limit = "0" if live else "25"
        assert f"\r\n\r\n{limit}" in body or f"\n\n{limit}" in body
        preview = page.locator("#processed-preview")
        playwright.expect(preview).to_be_visible()
        playwright.expect(page.locator("#clips")).to_contain_text("Đang ghi" if live else "Tạm đánh dấu")
        assert page.locator("#download-summary").is_hidden()
        assert page.locator(".source-panel").is_hidden()
        assert page.locator("#lane-canvas").is_hidden()
        toggle = page.locator("#preview-toggle")
        if live:
            playwright.expect(page.locator("#processed-note")).to_contain_text("thời gian quan sát")
            playwright.expect(page.locator("#summary-stats")).to_contain_text("Hiển thị 29,8 FPS")
            playwright.expect(toggle).to_be_visible()
            toggle.click()
            playwright.expect(preview).to_be_hidden()
            assert page.locator("#lane-preview iframe").is_visible()
            playwright.expect(toggle).to_have_text("Xem khung phân tích")
            toggle.click()
            playwright.expect(preview).to_be_visible()
            playwright.expect(toggle).to_have_text("Xem nguồn trực tiếp")
        else:
            assert toggle.is_hidden()
        job.update(status="done", events=[], metrics={"frames_processed": 25, "violation_events": 0, "clips": 0})
        playwright.expect(page.locator("#download-summary")).to_be_visible()
        assert preview.is_hidden() and preview.get_attribute("src") is None
        assert page.locator("#clips [data-pending]").count() == 0
        assert page.locator("#lane-preview iframe").is_visible()
        browser.close()


def test_security_headers_and_native_progress(client):
    index = client.get("/")
    csp = index.headers.get("content-security-policy", "")
    assert "script-src 'self'" in csp
    assert "frame-src https://www.youtube.com" in csp
    assert index.headers["x-content-type-options"] == "nosniff"
    assert index.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert index.headers["permissions-policy"] == "camera=(), microphone=(), geolocation=()"
    assert 'id="progress-track" max="100"' in index.text
    assert 'id="progress-fill"' not in index.text

    static = client.get("/static/app.js")
    assert index.headers["cache-control"] == static.headers["cache-control"] == "no-cache"
    assert "frame-src 'none'" in static.headers["content-security-policy"]


def test_old_frame_picking_endpoint_removed(client):
    assert client.post("/api/frames", data={}).status_code == 404


def test_health_and_config(client):
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    config = client.get("/api/config")
    assert config.status_code == 200
    data = config.json()
    assert data["sample_available"] is True
    assert data["lanes"] == ["lane_1", "lane_2"]
    assert data["camera_source"] is None
    assert data["max_upload_mb"] > 0
    assert data["default_max_frames"] == 0
    assert "max_lanes" not in data
    assert len(data["trapezoid_fractions"]) == 4
    assert data["trapezoid_fractions"][0][0] > 0.5
    assert [lane["name"] for lane in data["reference_lanes"]] == ["lane_1", "lane_2"]
    assert all(len(lane["points"]) == 4 for lane in data["reference_lanes"])
    # Geometry làn mẫu lấy từ samples/lanes.json, không chia đôi cứng 50-50.
    lane_1 = data["reference_lanes"][0]["points"]
    lane_2 = data["reference_lanes"][1]["points"]
    top_x = sorted(point[0] for point in lane_1 + lane_2 if point[1] < 180)
    assert len(top_x) == 4
    assert abs((top_x[1] + top_x[2]) / 2 - (top_x[0] + top_x[3]) / 2) > 1


def test_default_settings_point_to_six_class_model():
    settings = Settings.from_env()
    assert settings.weights.name == "yolo11n_6c_ft.pt"
    assert settings.max_frames == 0


def test_rejects_non_video_upload(client):
    response = client.post(
        "/api/jobs",
        files={"video": ("note.txt", b"not a video", "text/plain")},
        data={"min_frames": "10", "max_frames": "100"},
    )
    assert response.status_code == 400
    assert "video" in response.json()["detail"].lower()


def test_upload_saves_input_and_scaled_custom_lanes(settings, tmp_path):
    video = tmp_path / "tiny.mp4"
    _write_video(video, (320, 180))
    lanes = [
        {
            "name": "lane_1",
            "points": [[192, 36], [320, 36], [320, 180], [128, 180]],
        },
        {
            "name": "lane_2",
            "points": [[64, 36], [192, 36], [128, 180], [0, 180]],
        },
    ]
    app = create_app(settings, runner=_dummy_runner, start_worker=False)
    with TestClient(app) as client, video.open("rb") as handle:
        response = client.post(
            "/api/jobs",
            files={"video": ("tiny.mp4", handle, "video/mp4")},
            data={
                "lanes_json": json.dumps(lanes),
                "lanes_width": "640",
                "lanes_height": "360",
                "min_frames": "3",
                "max_frames": "50",
            },
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["id"]
        assert response.json()["config"]["use_default_lanes"] is False

        app.state.manager._run(job_id)
        job = client.get(f"/api/jobs/{job_id}").json()

    assert job["status"] == "done"
    job_dir = settings.runs_dir / job_id
    assert (job_dir / "input.mp4").stat().st_size == video.stat().st_size

    saved = json.loads((job_dir / "lanes.json").read_text(encoding="utf-8"))
    assert len(saved) == 2
    assert saved[0]["points"][0] == [96.0, 18.0]
    assert saved[0]["points"][2] == [160.0, 90.0]


def test_upload_without_lanes_falls_back_to_scaled_default_lanes(settings, tmp_path):
    video = tmp_path / "tiny.mp4"
    _write_video(video, (320, 180))

    app = create_app(settings, runner=_dummy_runner, start_worker=False)
    with TestClient(app) as client:
        with video.open("rb") as handle:
            response = client.post(
                "/api/jobs",
                files={"video": ("tiny.mp4", handle, "video/mp4")},
                data={"min_frames": "3", "max_frames": "50"},
            )
        assert response.status_code == 202, response.text
        job_id = response.json()["id"]
        assert response.json()["config"]["use_default_lanes"] is True
        app.state.manager._run(job_id)
        assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"

    job_dir = settings.runs_dir / job_id
    lanes = json.loads((job_dir / "lanes.json").read_text(encoding="utf-8"))
    assert lanes[0]["points"][0] == [276.0, 173.0]


def test_upload_rejects_bad_lanes_json(settings, tmp_path):
    video = tmp_path / "tiny.mp4"
    _write_video(video, (320, 180))
    app = create_app(settings, runner=_dummy_runner, start_worker=False)
    with TestClient(app) as client, video.open("rb") as handle:
        response = client.post(
            "/api/jobs",
            files={"video": ("tiny.mp4", handle, "video/mp4")},
            data={"lanes_json": "khong-phai-json", "min_frames": "3", "max_frames": "50"},
        )
    assert response.status_code == 400


def test_invalid_lane_schema():
    with pytest.raises(PipelineError):
        validate_lanes([])

    with pytest.raises(PipelineError):
        validate_lanes([{"name": "lane_x", "points": [[0, 0], [10, 0], [10, 10]]}])

    with pytest.raises(PipelineError):
        validate_lanes([{"name": "lane_1", "points": [[0, 0], [10, 0], [10, 10]]}])
    with pytest.raises(PipelineError):
        validate_lanes(
            [
                {"name": "lane_1", "points": [[0, 0], [10, 0], [10, 10]]},
                {"name": "lane_2", "points": [[10, 0], [20, 0], [20, 10]]},
                {"name": "lane_3", "points": [[20, 0], [30, 0], [30, 10]]},
            ]
        )


def test_scale_lanes_preserves_relative_geometry():
    lanes = validate_lanes(
        [
            {"name": "lane_1", "points": [[0, 0], [320, 0], [320, 360], [0, 360]]},
            {"name": "lane_2", "points": [[320, 0], [640, 0], [640, 360], [320, 360]]},
        ]
    )
    scaled = scale_lanes(lanes, 640, 360, 1280, 720)
    assert scaled[0]["points"] == [
        [0.0, 0.0],
        [640.0, 0.0],
        [640.0, 719.0],
        [0.0, 719.0],
    ]


def test_confirm_violations_requires_consecutive_run():
    rows = []
    for frame in range(1, 13):
        rows.append(
            {
                "frame": frame,
                "track_id": 1,
                "class_name": "car",
                "lane_name": "lane_1",
                "bottom_y": float(100 - 5 * (frame - 1)),
            }
        )
    for frame in range(1, 13):
        rows.append(
            {
                "frame": frame,
                "track_id": 2,
                "class_name": "motorbike",
                "lane_name": "lane_1",
                "bottom_y": float(100 - 5 * (frame - 1)),
            }
        )
    for frame in range(1, 6):
        rows.append(
            {
                "frame": frame,
                "track_id": 3,
                "class_name": "car",
                "lane_name": "lane_1",
                "bottom_y": float(100 - 5 * (frame - 1)),
            }
        )

    result = confirm_violations(pd.DataFrame(rows), min_frames=10)
    confirmed = result[result["confirmed_violation"]]

    assert set(confirmed["track_id"]) == {1}
    assert len(confirmed) == 12
    assert result[result["track_id"] == 3]["confirmed_violation"].sum() == 0


def test_clip_and_thumb_served_while_job_running(settings, tmp_path):
    video = tmp_path / "tiny.mp4"
    _write_video(video, (320, 180))
    app = create_app(settings, runner=lambda *_: {}, start_worker=False)
    with TestClient(app) as client:
        with video.open("rb") as handle:
            response = client.post(
                "/api/jobs",
                files={"video": ("tiny.mp4", handle, "video/mp4")},
                data={"min_frames": "3", "max_frames": "50"},
            )
        assert response.status_code == 202, response.text
        job_id = response.json()["id"]
        job_dir = settings.runs_dir / job_id
        (job_dir / "clips").mkdir(exist_ok=True)
        (job_dir / "thumbs").mkdir(exist_ok=True)
        (job_dir / "clips" / "id_1_car_wrong_lane_event1.mp4").write_bytes(b"fake")
        (job_dir / "thumbs" / "id_1_car_wrong_lane_event1.jpg").write_bytes(b"fake")

        # Job vẫn queued/running nhưng clip đã ghi xong: phải phục vụ được.
        clip = client.get(f"/api/jobs/{job_id}/clips/id_1_car_wrong_lane_event1.mp4")
        thumb = client.get(f"/api/jobs/{job_id}/thumbs/id_1_car_wrong_lane_event1.jpg")
        assert clip.status_code == 200
        assert clip.content == b"fake"
        assert thumb.status_code == 200

        # File chưa ghi xong thì 404, không phải 409.
        missing = client.get(f"/api/jobs/{job_id}/clips/id_9_car_wrong_lane_event1.mp4")
        assert missing.status_code == 404


@pytest.mark.parametrize("recording", [False, True])
def test_recorded_results_visible_before_eof(settings, tmp_path, monkeypatch, recording, preview_ready):
    """Pause the actual worker mid-file so the API cannot accidentally return final results."""
    video = tmp_path / "input.mp4"
    _write_video(video, frames=15)
    lanes = [
        {"name": "lane_1", "points": [[160, 0], [319, 0], [319, 179], [160, 179]]},
        {"name": "lane_2", "points": [[0, 0], [159, 0], [159, 179], [0, 179]]},
    ]
    reached, resume = Event(), Event()
    before_end = []

    class Tracker:
        def __init__(self, *args):
            self.info = {"device": "cpu"}

        def __call__(self, image, frame, epoch, pts):
            if frame == 4:
                reached.set()
                assert resume.wait(10)
            if frame in (8, 10):
                before_end.append(app.state.manager.get(job_id))
            if frame in (4, 9):
                return [], {}
            # The second sequence qualifies at frame 7, then reverses direction.
            y = 140 if frame == 8 else 140 - (frame - 1) * 8
            return [{
                "frame": frame, "pts_sec": pts, "source_epoch": epoch, "track_id": 1,
                "class_name": "car", "confidence": .9, "bottom_x": 200, "bottom_y": y,
                "center_x": 200, "center_y": y - 10, "x1": 180, "x2": 220, "y1": y - 20, "y2": y,
            }], {}

    monkeypatch.setattr("webapp.pipeline.Tracker", Tracker)
    monkeypatch.setattr("webapp.pipeline.pick_device", lambda _: "cpu")
    monkeypatch.setattr("webapp.pipeline.check_live_status", lambda *a, **kw: {"live": False})
    monkeypatch.setattr("webapp.pipeline.resolve_media_source", lambda _: str(video))
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        data = {"lanes_json": json.dumps(lanes), "lanes_width": 320, "lanes_height": 180,
                "min_frames": 3, "max_frames": 12}
        files = None
        if recording:
            data["source"] = "https://youtu.be/example"
        else:
            files = {"video": ("input.mp4", video.read_bytes(), "video/mp4")}
        created = client.post("/api/jobs", data=data, files=files)
        assert created.status_code == 202, created.text
        job_id = created.json()["id"]
        url = f"/api/jobs/{job_id}"
        worker = pool.submit(app.state.manager._run, job_id)
        try:
            assert reached.wait(5), client.get(url).json()
            assert preview_ready.wait(3)
            job = client.get(url).json()
            assert job["status"] == "running"
            assert job["video"]["is_live"] is False
            assert job["metrics"]["frames_processed"] == 3
            assert job["metrics"]["end_to_end_fps"] > 0
            assert job["events"][0]["evidence"] == "pending"
            assert job["events"][0]["provisional"]
            assert job["preview_url"] == url + "/preview.mjpg"
            assert job["summary"][0]["violation_frames"] == 3
            assert client.get(url + "/summary.csv").status_code == 409
            assert client.get("/api/jobs/000000000000/preview.mjpg").status_code == 404
            owner, jpeg = app.state.manager.preview
            assert owner == job_id
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            assert image.shape[:2] == (180, 320) and image.std() > 1
        finally:
            resume.set()
        worker.result(timeout=15)
        final = client.get(url).json()
        assert final["status"] == "done", final["error"]
        assert [j["metrics"]["violation_events"] for j in before_end] == [2, 1]
        assert final["metrics"]["frames_processed"] == 12
        assert final["metrics"]["violation_events"] == final["metrics"]["clips"] == 2
        assert final["metrics"]["dropped_inference_total"] == 0
        assert final["summary"][0]["violation_runs"] == 2
        assert [(e["first_frame"], e["last_frame"], e["encoded"]) for e in final["events"]] == [
            (1, 3, 3), (10, 12, 3),
        ]
        assert [e["event"] for e in final["events"]] == [1, 2]
        assert all(client.get(e["clip_url"]).status_code == 200 for e in final["events"])
        assert app.state.manager.preview is None
        assert client.get(url + "/preview.mjpg").status_code == 404
        assert client.get(url + "/summary.csv").status_code == 200
        detail = pd.read_csv(settings.runs_dir / job_id / "traffic_violations_detail.csv")
        assert detail.frame.tolist() == [1, 2, 3, 10, 11, 12]


def test_stop_sample_with_overlapping_vehicles(settings, monkeypatch):
    """Keep the completed clip and discard the other vehicle's unfinished sequence."""
    class Tracker:
        def __init__(self, *args):
            self.info = {"device": "cpu"}

        def __call__(self, image, frame, epoch, pts):
            if frame == 5:
                running = client.get(url).json()
                assert running["metrics"]["violation_events"] == 2
                assert [e["provisional"] for e in running["events"]] == [False, True]
                assert client.post(url + "/cancel").status_code == 202
            y = 340 - 12 * frame
            return [
                {"frame": frame, "track_id": track, "class_name": cls, "bottom_x": x, "bottom_y": y,
                 "x1": x - 10, "x2": x + 10, "y1": y - 20, "y2": y}
                for track, cls, x in [(1, "car", 465), (2, "motorbike", 390)]
                if track == 2 or frame <= 3
            ], {}

    monkeypatch.setattr("webapp.pipeline.Tracker", Tracker)
    monkeypatch.setattr("webapp.pipeline.pick_device", lambda _: "cpu")
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        job = client.post("/api/jobs/sample", data={"min_frames": 3, "max_frames": 10}).json()
        url = f"/api/jobs/{job['id']}"
        app.state.manager._run(job["id"])
        stopped = client.get(url).json()
        assert stopped["status"] == "cancelled", stopped["error"]
        assert "preview_url" not in stopped and app.state.manager.preview is None
        assert stopped["metrics"]["violation_events"] == stopped["metrics"]["clips"] == 1
        event, = stopped["events"]
        assert event["track_id"] == 1 and event["encoded"] == 3
        assert client.get(event["clip_url"]).status_code == 200
        assert client.get(event["thumbnail_url"]).status_code == 200
        root = settings.runs_dir / job["id"]
        assert list(root.rglob("*.jpg")) == [root / "thumbs" / event["thumbnail"]]
        assert {p.name for p in root.rglob("*.mp4")} == {"input.mp4", event["clip"]}


def test_stream_preview_visible_before_job_finishes(settings, monkeypatch, preview_ready):
    from webapp.capture import LiveCapture, Packet

    reached, resume = Event(), Event()
    images = [np.zeros((100, 100, 3), np.uint8) for _ in range(5)]
    lanes = [{"name": f"lane_{i}", "points": [[x, 0], [x+49, 0], [x+49, 99], [x, 99]]}
             for i, x in [(1, 50), (2, 0)]]

    def packets(capture, check_stop):
        capture.info.update(width=100, height=100, fps=5, is_live=True)
        for index, image in enumerate(images):
            if index == 3:
                reached.set()
                assert resume.wait(5)
            check_stop()
            capture.decoded += 1
            yield Packet(index+1, 0, index / 5, 0, image)

    class Tracker:
        def __init__(self, *args):
            self.info = {"device": "cpu"}

        def __call__(self, image, frame, epoch, pts):
            return [{"frame": frame, "pts_sec": pts, "track_id": 1, "class_name": "car",
                     "bottom_x": 70, "bottom_y": 90-frame*8, "x1": 60, "y1": 50, "x2": 80, "y2": 70}], {}

    monkeypatch.setattr(LiveCapture, "_read", lambda capture: None)
    monkeypatch.setattr(LiveCapture, "packets", packets)
    monkeypatch.setattr("webapp.main.probe_video", lambda _: {"width": 100, "height": 100, "fps": 5, "frame_count": 0})
    monkeypatch.setattr("webapp.pipeline.pick_device", lambda _: "cpu")
    monkeypatch.setattr("webapp.live.Tracker", Tracker)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        job = client.post("/api/jobs", data={
            "source": "rtsp://example.invalid/camera", "lanes_json": json.dumps(lanes),
            "lanes_width": 100, "lanes_height": 100,
        }).json()
        url = f"/api/jobs/{job['id']}"
        worker = pool.submit(app.state.manager._run, job["id"])
        try:
            assert reached.wait(5)
            assert preview_ready.wait(3)
            running = client.get(url).json()
            assert running["status"] == "running" and running["video"]["is_live"]
            assert running["preview_url"] == url + "/preview.mjpg"
            assert running["metrics"]["frames_processed"] == 3
            assert running["events"][0]["evidence"] == "pending"
            assert app.state.manager.preview[0] == job["id"]
            assert client.post(url + "/cancel").status_code == 202
        finally:
            resume.set()
        worker.result(timeout=5)
        stopped = client.get(url).json()
        assert stopped["status"] == "cancelled"
        assert stopped["metrics"]["clips"] == 1
        assert app.state.manager.preview is None
        assert client.get(url + "/preview.mjpg").status_code == 404
        assert not any(image.any() for image in images)


def test_job_response_has_no_absolute_paths(client):
    response = client.get("/api/jobs/000000000000")
    assert response.status_code == 404
    assert str(ROOT) not in response.text


def test_camera_job_rejects_missing_video_and_invalid_source(client):
    response = client.post(
        "/api/jobs",
        data={"source": "20221003-115037.mp4", "min_frames": "10", "max_frames": "100"},
    )
    assert response.status_code == 400
    assert "rtsp" in response.json()["detail"].lower()


def test_camera_job_with_stream_source(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "webapp.main.probe_video",
        lambda source: {"width": 640, "height": 360, "fps": 25.0, "frame_count": 0},
    )

    app = create_app(settings, runner=_dummy_runner, start_worker=False)
    with TestClient(app) as camera_client:
        response = camera_client.post(
            "/api/jobs",
            data={"source": "rtsp://127.0.0.1:8554/cam1", "min_frames": "3", "max_frames": "50"},
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["id"]
        job = camera_client.get(f"/api/jobs/{job_id}").json()
        assert job["source"] == "camera"
        assert job["source_ref"] == "rtsp://127.0.0.1:8554/cam1"
        assert job["video_name"] == "camera_stream"

        # Live: max_frames=0 = chạy đến khi bấm Dừng.
        unlimited = camera_client.post(
            "/api/jobs",
            data={
                "source": "rtsp://127.0.0.1:8554/cam1",
                "min_frames": "3",
                "max_frames": "0",
            },
        )
        assert unlimited.status_code == 202, unlimited.text
        assert unlimited.json()["config"]["max_frames"] == 0

        camera_client.app.state.manager._run(job_id)
        job = camera_client.get(f"/api/jobs/{job_id}").json()

    assert job["status"] == "done"
    job_dir = settings.runs_dir / job_id
    assert (job_dir / "lanes.json").is_file()
    assert not (job_dir / "input.mp4").exists()


def test_camera_job_accepts_inline_lanes_and_scales(settings, monkeypatch):
    monkeypatch.setattr(
        "webapp.main.probe_video",
        lambda source: {"width": 1280, "height": 720, "fps": 25.0, "frame_count": 0},
    )
    lanes = [
        {"name": "lane_1", "points": [[100, 100], [200, 100], [200, 200], [100, 200]]},
        {"name": "lane_2", "points": [[200, 100], [300, 100], [300, 200], [200, 200]]},
    ]
    app = create_app(settings, runner=_dummy_runner, start_worker=False)
    with TestClient(app) as camera_client:
        response = camera_client.post(
            "/api/jobs",
            data={
                "source": "rtsp://127.0.0.1:8554/cam1",
                "lanes_json": json.dumps(lanes),
                "lanes_width": "640",
                "lanes_height": "360",
                "min_frames": "3",
                "max_frames": "50",
            },
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["id"]
        saved = json.loads(
            (settings.runs_dir / job_id / "lanes.json").read_text(encoding="utf-8")
        )
    assert saved[0]["points"][0] == [200.0, 200.0]


def test_sample_job_with_camera_source_copies_lanes(settings):
    camera_settings = Settings(
        root=settings.root,
        runs_dir=settings.runs_dir,
        weights=settings.weights,
        sample_video=settings.sample_video,
        default_lanes=settings.default_lanes,
        camera_source="rtsp://127.0.0.1:8554/cam1",
    )
    app = create_app(camera_settings, runner=lambda *_: {}, start_worker=False)
    with TestClient(app) as camera_client:
        response = camera_client.post("/api/jobs/sample")
        assert response.status_code == 202, response.text
        job = response.json()
        assert job["source"] == "camera"

    job_dir = camera_settings.runs_dir / job["id"]
    assert (job_dir / "lanes.json").is_file()
    assert not (job_dir / "input.mp4").exists()


def test_sample_job_accepts_custom_lanes(settings):
    app = create_app(settings, runner=lambda *_: {}, start_worker=False)
    lanes = [
        {
            "name": "lane_1",
            "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
            "allowed_classes": ["bus"],
        },
        {
            "name": "lane_2",
            "points": [[100, 0], [200, 0], [200, 100], [100, 100]],
        },
    ]
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs/sample", data={"lanes_json": json.dumps(lanes)}
        )
        assert response.status_code == 202, response.text
        job = response.json()

    saved = json.loads((settings.runs_dir / job["id"] / "lanes.json").read_text())
    assert saved[0]["allowed_classes"] == ["bus"]


def test_sample_job_with_custom_lanes_does_not_need_default_file(settings, tmp_path):
    edge = Settings(
        root=settings.root,
        runs_dir=settings.runs_dir,
        weights=settings.weights,
        sample_video=settings.sample_video,
        default_lanes=tmp_path / "khong-co.json",
    )
    app = create_app(edge, runner=lambda *_: {}, start_worker=False)
    lanes = [
        {"name": "lane_1", "points": [[0, 0], [100, 0], [100, 100], [0, 100]]},
        {"name": "lane_2", "points": [[100, 0], [200, 0], [200, 100], [100, 100]]},
    ]
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs/sample", data={"lanes_json": json.dumps(lanes)}
        )
    assert response.status_code == 202, response.text


def test_sample_job_rejects_invalid_lanes(settings):
    app = create_app(settings, runner=lambda *_: {}, start_worker=False)
    with TestClient(app) as client:
        response = client.post("/api/jobs/sample", data={"lanes_json": "khong-phai-json"})
    assert response.status_code == 400


def test_cancel_queued_job(settings):
    app = create_app(settings, runner=lambda *_: {}, start_worker=False)
    with TestClient(app) as client:
        job = client.post("/api/jobs/sample").json()
        response = client.post(f"/api/jobs/{job['id']}/cancel")
        assert response.status_code == 202, response.text
        assert response.json()["status"] == "cancelled"
        again = client.post(f"/api/jobs/{job['id']}/cancel")
        assert again.status_code == 409


def test_is_stream_source():
    assert is_stream_source("rtsp://127.0.0.1:8554/cam1")
    assert is_stream_source("RTSP://127.0.0.1:8554/cam1")
    assert is_stream_source("rtmp://10.0.0.5/live/cam")
    assert is_stream_source("http://192.168.1.50:8080/video")
    assert not is_stream_source("/tmp/video.mp4")
    assert not is_stream_source("20221003-115037.mp4")


def test_lanes_json_serialization_roundtrip():
    data = json.loads(
        json.dumps(
            validate_lanes(
                [
                    {"name": "lane_1", "points": [[0, 0], [100, 0], [100, 100]]},
                    {"name": "lane_2", "points": [[100, 0], [200, 0], [200, 100]]},
                ]
            )
        )
    )
    assert [item["name"] for item in data] == ["lane_1", "lane_2"]
    assert len(data[1]["points"]) == 3


def test_lanes_from_trapezoid_orders_lane_1_rightmost():
    lanes = lanes_from_trapezoid(
        top_left=[100, 10],
        top_right=[200, 10],
        bottom_left=[0, 100],
        bottom_right=[300, 100],
    )
    assert [lane["name"] for lane in lanes] == ["lane_1", "lane_2"]
    assert all(len(lane["points"]) == 4 for lane in lanes)
    assert max(p[0] for p in lanes[0]["points"]) > max(p[0] for p in lanes[1]["points"])
    assert lanes[0]["points"][0] == [200.0, 10.0]
    assert lanes[0]["points"][3] == [300.0, 100.0]


def test_validate_lanes_requires_exactly_two_lanes():
    lane_1 = {"name": "lane_1", "points": [[0, 0], [10, 0], [0, 10]]}
    lane_2 = {"name": "lane_2", "points": [[10, 0], [20, 0], [20, 10]]}
    lane_3 = {"name": "lane_3", "points": [[20, 0], [30, 0], [30, 10]]}
    for raw in ([], [lane_1], [lane_1, lane_2, lane_3]):
        with pytest.raises(PipelineError):
            validate_lanes(raw)


def test_two_lane_rules():
    assert is_wrong_lane("car", "lane_1") is True
    assert is_wrong_lane("motorbike", "lane_1") is False
    assert is_wrong_lane("bicycle", "lane_1") is False
    assert is_wrong_lane("car", "lane_2") is False
    assert is_wrong_lane("motorbike", "lane_2") is True
    assert is_wrong_lane("car", "lane_3") is False
    assert is_wrong_lane("motorbike", "lane_3") is False
    assert is_wrong_lane("car", "unknown") is False
    assert is_wrong_lane("motorcycle", "lane_2") is False


def test_rules_cover_two_lanes():
    for number in (1, 2):
        lane = f"lane_{number}"
        if number == 1:
            assert is_wrong_lane("motorbike", lane) is False
            assert is_wrong_lane("bicycle", lane) is False
            assert is_wrong_lane("car", lane) is True
        else:
            assert is_wrong_lane("motorbike", lane) is True
            assert is_wrong_lane("car", lane) is False
            assert is_wrong_lane("bus", lane) is False
            assert is_wrong_lane("truck", lane) is False
            assert is_wrong_lane("van", lane) is False


def test_allowed_classes_override_lane_default():
    lanes = validate_lanes(
        [
            {
                "name": "lane_1",
                "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
            },
            {
                "name": "lane_2",
                "points": [[100, 0], [200, 0], [200, 100], [100, 100]],
                "allowed_classes": ["bus"],
            },
        ]
    )
    allowed = lanes[1]["allowed_classes"]
    assert allowed == ["bus"]
    assert is_wrong_lane("car", "lane_2", allowed) is True
    assert is_wrong_lane("bus", "lane_2", allowed) is False
    assert is_wrong_lane("motorbike", "lane_2", allowed) is True


@pytest.mark.parametrize("allowed", [[], ["ufo"], "car", ["motorcycle"]])
def test_allowed_classes_must_be_non_empty_vehicle_list(allowed):
    with pytest.raises(PipelineError):
        validate_lanes(
            [
                {
                    "name": "lane_1",
                    "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
                    "allowed_classes": allowed,
                },
                {
                    "name": "lane_2",
                    "points": [[100, 0], [200, 0], [200, 100], [100, 100]],
                },
            ]
        )


def test_scale_lanes_preserves_allowed_classes():
    lanes = validate_lanes(
        [
            {
                "name": "lane_1",
                "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
                "allowed_classes": ["motorbike", "bicycle"],
            },
            {
                "name": "lane_2",
                "points": [[100, 0], [200, 0], [200, 100], [100, 100]],
            },
        ]
    )
    scaled = scale_lanes(lanes, 200, 100, 400, 200)
    assert scaled[0]["allowed_classes"] == ["bicycle", "motorbike"]
