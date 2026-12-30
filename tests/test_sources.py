import json

import pytest
from fastapi.testclient import TestClient

from webapp.config import ROOT, Settings
from webapp.main import create_app
from webapp.sources import (
    SourceError,
    check_live_status,
    is_media_url,
    is_youtube_url,
    load_sample_sources,
    resolve_stream_url,
)


def test_url_classification():
    assert is_youtube_url("https://www.youtube.com/live/sJvEFrG0wq0") is True
    assert is_youtube_url("https://youtu.be/abc") is True
    assert is_youtube_url("https://example.com/live") is False
    assert is_media_url("https://www.youtube.com/live/sJvEFrG0wq0") is True
    assert is_media_url("rtsp://camera:8554/cam1") is True
    assert is_media_url("khong-phai-url") is False


def test_resolve_stream_url_passthrough_for_non_youtube():
    assert resolve_stream_url("rtsp://camera:8554/cam1") == "rtsp://camera:8554/cam1"
    assert resolve_stream_url("/tmp/video.mp4") == "/tmp/video.mp4"


def test_check_live_status_rejects_non_youtube_without_network():
    status = check_live_status("https://example.com/live")
    assert status["live"] is None
    assert "YouTube" in status["error"]


def test_load_sample_sources_validates_items(tmp_path):
    path = tmp_path / "sources.json"
    path.write_text(
        json.dumps(
            [
                {"id": "a", "label": "Live A", "url": "https://www.youtube.com/live/a"},
                {"label": "Thiếu url"},
                {"url": "khong-phai-url"},
                {"id": "b", "label": "RTSP", "url": "rtsp://camera:8554/cam1"},
            ]
        ),
        encoding="utf-8",
    )
    sources = load_sample_sources(path)
    assert [item["id"] for item in sources] == ["a", "b"]
    assert sources[0]["kind"] == "youtube_live"
    assert sources[1]["kind"] == "stream"


def test_load_sample_sources_missing_file(tmp_path):
    assert load_sample_sources(tmp_path / "khong-co.json") == []


def test_shipped_sample_sources_include_new_live_urls():
    sources = load_sample_sources(ROOT / "samples/sample_sources.json")
    urls = {item["url"] for item in sources}
    assert "https://www.youtube.com/live/b7x5UeQbmHI" in urls
    assert "https://youtu.be/YBwqTx-RysU" in urls
    assert "https://youtu.be/FEWR7aFXfp4" in urls
    assert "https://youtu.be/p3Ya3IBz80k" in urls
    assert "https://youtu.be/jdA_VR_ed3w" in urls
    assert "https://youtu.be/3O2VgJpjNEw" in urls
    assert all(item["kind"] == "youtube_live" for item in sources)


@pytest.fixture
def settings(tmp_path):
    sources = tmp_path / "sources.json"
    sources.write_text(
        json.dumps(
            [
                {
                    "id": "live",
                    "label": "Live mẫu",
                    "url": "https://www.youtube.com/live/sJvEFrG0wq0",
                }
            ]
        ),
        encoding="utf-8",
    )
    return Settings(
        root=ROOT,
        runs_dir=tmp_path / "runs",
        weights=ROOT / "models/yolo11n.pt",
        sample_video=ROOT / "samples/20221003-115037.mp4",
        default_lanes=ROOT / "samples/lanes.json",
        sources_file=sources,
    )


def test_sources_endpoint(settings):
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        response = client.get("/api/sources")
    assert response.status_code == 200
    assert response.json()["sources"][0]["label"] == "Live mẫu"


def test_live_status_rejects_unknown_url(settings):
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        response = client.get(
            "/api/live-status", params={"url": "https://www.youtube.com/live/khac"}
        )
    assert response.status_code == 400


def test_live_status_returns_shape_for_known_url(settings, monkeypatch):
    def fake_status(url, timeout=25):
        return {"url": url, "live": True, "title": "Giả lập", "checked_at": 0, "error": None}

    monkeypatch.setattr("webapp.main.check_live_status", fake_status)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        response = client.get(
            "/api/live-status",
            params={"url": "https://www.youtube.com/live/sJvEFrG0wq0"},
        )
    assert response.status_code == 200
    assert response.json()["live"] is True


def test_resolve_stream_url_raises_without_ytdlp(monkeypatch):
    monkeypatch.setattr("webapp.sources.shutil.which", lambda _: None)
    with pytest.raises(SourceError):
        resolve_stream_url("https://www.youtube.com/live/abc")
