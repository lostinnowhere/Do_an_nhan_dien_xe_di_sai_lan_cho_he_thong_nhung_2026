"""Nguồn video mẫu và kiểm tra trạng thái live.

YouTube live không mở trực tiếp bằng OpenCV được: cần yt-dlp đổi trang
watch thành URL luồng (HLS/DASH) trước. Module này giữ phần đó tách khỏi
pipeline để dễ test.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

CACHE_TTL_SEC = 45.0
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()


class SourceError(RuntimeError):
    """Không đọc/không mở được nguồn video."""


def is_media_url(value: str) -> bool:
    parsed = urlparse(str(value).strip())
    return parsed.scheme.lower() in {"http", "https", "rtsp", "rtmp"} and bool(parsed.netloc)


def is_youtube_url(value: str) -> bool:
    parsed = urlparse(str(value).strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower()
    return host in YOUTUBE_HOSTS or host.endswith(".youtube.com")


def _ytdlp() -> str:
    binary = shutil.which("yt-dlp") or shutil.which("youtube-dl")
    if not binary:
        raise SourceError("Chưa cài yt-dlp trong image")
    return binary


def _run(command: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SourceError(f"Hết thời gian chờ nguồn video ({timeout}s)") from exc
    except OSError as exc:
        raise SourceError(f"Không chạy được yt-dlp: {exc}") from exc


def resolve_stream_url(source: str, timeout: int = 60) -> str:
    """Đổi URL YouTube (live hoặc video) thành URL luồng mở được bằng OpenCV."""
    value = str(source).strip()
    if not is_youtube_url(value):
        return value

    result = _run(
        [
            _ytdlp(),
            "--no-warnings",
            "--no-playlist",
            "-f",
            ("best[height<=480][fps>=25][vcodec^=avc1]/best[height<=720][fps>=25][vcodec^=avc1]/"
             "best[height<=720][fps>=25]/best[height<=720]/bestvideo[height<=720]"),
            "-g",
            value,
        ],
        timeout,
    )
    if result.returncode != 0:
        raise SourceError("Không lấy được luồng YouTube phù hợp (tối đa 720p)")

    urls = [line.strip() for line in result.stdout.splitlines() if line.strip().startswith("http")]
    if not urls:
        raise SourceError("yt-dlp không trả về URL luồng")
    return urls[0]


def check_live_status(url: str, timeout: int = 25) -> dict[str, Any]:
    """Kiểm tra link có đang live không (có cache ngắn để không gọi liên tục).
    Trả về: live, title, error. Khi live=false có thể thêm available_recording_url."""
    value = str(url).strip()
    now = time.time()
    with _CACHE_LOCK:
        cached = _CACHE.get(value)
        if cached and now - cached[0] < CACHE_TTL_SEC:
            return dict(cached[1])

    payload: dict[str, Any] = {
        "url": value,
        "live": None,
        "title": None,
        "available_recording_url": None,
        "checked_at": now,
        "error": None,
    }
    try:
        if not is_youtube_url(value):
            raise SourceError("Chỉ kiểm tra trạng thái live cho link YouTube")
        # Kiểm tra live status
        result = _run(
            [
                _ytdlp(),
                "--no-warnings",
                "--no-playlist",
                "--simulate",
                "--print",
                "%(is_live)s\t%(title)s",
                value,
            ],
            timeout,
        )
        if result.returncode != 0:
            lines = (result.stderr or result.stdout).strip().splitlines()
            raise SourceError(lines[-1] if lines else "yt-dlp báo lỗi")
        first = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
        live_text, _, title = first.partition("\t")
        payload["live"] = live_text.strip().lower() == "true"
        payload["title"] = title.strip() or None

        # Nếu không live, thử tìm recording URL disponible
        if not payload["live"]:
            rec_url = _get_youtube_recorded_url(value)
            if rec_url:
                payload["available_recording_url"] = rec_url
    except SourceError as exc:
        payload["error"] = str(exc)

    payload["checked_at"] = time.time()
    with _CACHE_LOCK:
        _CACHE[value] = (payload["checked_at"], dict(payload))
    return payload


def _get_youtube_recorded_url(youtube_live_url: str, timeout: int = 60) -> str | None:
    """Lấy URL video đã đăng (recorded) từ YouTube live link.
    Sử dụng yt-dlp -j extract info và lấy webpage_url (video watch page)."""
    try:
        result = _run(
            [
                _ytdlp(),
                "--no-warnings",
                "--no-playlist",
                "--simulate",
                "-j",
                youtube_live_url,
            ],
            timeout,
        )
        if result.returncode != 0:
            return None
        # Parse JSON output from yt-dlp
        info = json.loads(result.stdout.strip())
        # Kiểm tra xem vẫn là live hay đã kết thúc
        if info.get("live_status") == "live":
            return None  # Chưa kết thúc, không có recording nhưng báo live
        # Lấy webpage_url là URL video watch page (dùng cho video đã đăng)
        webpage_url = info.get("webpage_url")
        if webpage_url:
            # Chuyển livestream URL thành video watch URL nếu cần
            # Ví dụ: https://www.youtube.com/live/abc → https://www.youtube.com/watch?v=abc
            video_id = youtube_live_url.split("/live/")[-1] if "/live/" in youtube_live_url else ""
            if video_id and "watch?v=" not in webpage_url:
                # Thêm video ID vào URL nếu đang ở dạng watch
                if "/watch/" in webpage_url:
                    # Đã là watch URL, giữ nguyên
                    return webpage_url
                return webpage_url
            return webpage_url
        return None
    except (json.JSONDecodeError, KeyError, TypeError):
        # Parse error or missing fields - return None if cannot extract recording URL
        return None


def load_sample_sources(path: Path) -> list[dict[str, Any]]:
    """Đọc danh sách nguồn mẫu; file thiếu hoặc hỏng thì trả danh sách rỗng."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    sources: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url", "")).strip()
        if not is_media_url(url):
            continue
        sources.append(
            {
                "id": str(item.get("id") or f"source_{index + 1}"),
                "label": str(item.get("label") or url),
                "url": url,
                "kind": str(item.get("kind") or ("youtube_live" if is_youtube_url(url) else "stream")),
            }
        )
    return sources
