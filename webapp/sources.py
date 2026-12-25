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
            "best[height<=480]/best[height<=720]/best",
            "-g",
            value,
        ],
        timeout,
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip().splitlines()
        detail = message[-1] if message else "không rõ lỗi"
        raise SourceError(f"Không lấy được luồng YouTube: {detail}")

    urls = [line.strip() for line in result.stdout.splitlines() if line.strip().startswith("http")]
    if not urls:
        raise SourceError("yt-dlp không trả về URL luồng")
    return urls[0]


def check_live_status(url: str, timeout: int = 25) -> dict[str, Any]:
    """Kiểm tra link có đang live không (có cache ngắn để không gọi liên tục)."""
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
        "checked_at": now,
        "error": None,
    }
    try:
        if not is_youtube_url(value):
            raise SourceError("Chỉ kiểm tra trạng thái live cho link YouTube")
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
    except SourceError as exc:
        payload["error"] = str(exc)

    payload["checked_at"] = time.time()
    with _CACHE_LOCK:
        _CACHE[value] = (payload["checked_at"], dict(payload))
    return payload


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
