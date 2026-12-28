"""Nguồn video mẫu và kiểm tra trạng thái phát trực tiếp.

YouTube phát trực tiếp không mở trực tiếp bằng OpenCV được: cần yt-dlp đổi
trang xem thành URL luồng (HLS/DASH) trước. Mô-đun này giữ phần đó tách khỏi
quy trình xử lý để dễ kiểm thử.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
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
        raise SourceError("Chưa cài yt-dlp trong ảnh Docker.")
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
        raise SourceError(f"Hết thời gian chờ nguồn video ({timeout} giây)") from exc
    except OSError as exc:
        raise SourceError(f"Không chạy được yt-dlp: {exc}") from exc


def select_live_format(source: str, resize_factor: Callable[[int, int], float]) -> dict[str, Any]:
    """Chỉ đọc danh sách định dạng; lấy luồng nhỏ nhất đủ điểm ảnh cho YOLO."""
    result = _run(
        [_ytdlp(), "--no-warnings", "--no-playlist", "--no-check-formats",
         "--print", "%(formats)j", source],
        timeout=8,
    )
    try:
        formats = json.loads(result.stdout) if result.returncode == 0 else None
    except json.JSONDecodeError:
        formats = None
    if not isinstance(formats, list):
        raise SourceError("Không lấy được danh sách độ phân giải YouTube")

    candidates = []
    for fmt in formats:
        if not isinstance(fmt, dict):
            continue
        w, h = fmt.get("width") or 0, fmt.get("height") or 0
        if not (isinstance(w, int) and isinstance(h, int) and 0 < w <= 1920 and 0 < h <= 1080):
            continue
        if (fmt.get("protocol") not in {"m3u8", "m3u8_native", "http", "https"}
                or fmt.get("vcodec") in (None, "none") or fmt.get("has_drm")
                or not fmt.get("format_id") or not is_media_url(fmt.get("url", ""))):
            continue
        # Nếu mọi luồng đều cần phóng to, chọn luồng cần phóng ít nhất.
        scale = resize_factor(w, h)
        if not math.isfinite(scale):
            continue
        fps = fmt.get("fps") or 0
        rank = (max(1.0, scale), w * h, fps < 25, not fmt["vcodec"].startswith("avc1"),
                abs(fps - 30), fmt.get("acodec") != "none", fmt.get("tbr") or float("inf"))
        candidates.append((rank, fmt))
    if not candidates:
        raise SourceError("Không có luồng video YouTube phù hợp trong giới hạn 1920×1080")
    return min(candidates, key=lambda pair: pair[0])[1]


def resolve_stream_url(source: str, timeout: int = 60, *, format_id: str | None = None) -> str:
    """Đổi đường liên kết YouTube (trực tiếp hoặc video) thành URL luồng mà OpenCV mở được."""
    value = str(source).strip()
    if not is_youtube_url(value):
        return value

    result = _run(
        [
            _ytdlp(),
            "--no-warnings",
            "--no-playlist",
            "-f",
            format_id or ("best[height<=480][fps>=25][vcodec^=avc1]/best[height<=720][fps>=25][vcodec^=avc1]/"
                          "best[height<=720][fps>=25]/best[height<=720]/bestvideo[height<=720]"),
            "-g",
            value,
        ],
        timeout,
    )
    if result.returncode != 0:
        if format_id:
            raise SourceError("Không kết nối lại được với định dạng YouTube đã chọn")
        raise SourceError("Không lấy được luồng YouTube phù hợp (tối đa 720p)")

    urls = [line.strip() for line in result.stdout.splitlines() if line.strip().startswith("http")]
    if not urls:
        raise SourceError("yt-dlp không trả về URL luồng")
    return urls[0]


def check_live_status(url: str, timeout: int = 25) -> dict[str, Any]:
    """Kiểm tra đường liên kết có đang phát trực tiếp không (có bộ nhớ đệm ngắn để không gọi liên tục).
    Trả về các trường live, title, error. Khi live=false có thể thêm available_recording_url."""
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
            raise SourceError("Chỉ kiểm tra trạng thái phát trực tiếp cho đường liên kết YouTube.")
        # Kiểm tra trạng thái phát trực tiếp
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

        # Nếu không phát trực tiếp, thử tìm URL bản ghi đã đăng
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
    """Lấy URL video đã đăng từ đường liên kết YouTube phát trực tiếp.
    Dùng yt-dlp -j để lấy thông tin và đọc webpage_url (trang xem video)."""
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
        # Phân tích đầu ra JSON của yt-dlp
        info = json.loads(result.stdout.strip())
        # Kiểm tra xem vẫn đang phát trực tiếp hay đã kết thúc
        if info.get("live_status") == "live":
            return None  # Chưa kết thúc, không có bản ghi nhưng báo đang phát trực tiếp
        # Lấy webpage_url là URL trang xem video (dùng cho video đã đăng)
        webpage_url = info.get("webpage_url")
        if webpage_url:
            # Chuyển URL phát trực tiếp thành URL trang xem video nếu cần
            # Ví dụ: https://www.youtube.com/live/abc → https://www.youtube.com/watch?v=abc
            video_id = youtube_live_url.split("/live/")[-1] if "/live/" in youtube_live_url else ""
            if video_id and "watch?v=" not in webpage_url:
                # Giữ nguyên URL trang xem video
                if "/watch/" in webpage_url:
                    # Đã là URL trang xem video, giữ nguyên
                    return webpage_url
                return webpage_url
            return webpage_url
        return None
    except (json.JSONDecodeError, KeyError, TypeError):
        # Lỗi phân tích hoặc thiếu trường – trả về None nếu không lấy được URL bản ghi
        return None


def load_sample_sources(path: Path) -> list[dict[str, Any]]:
    """Đọc danh sách nguồn mẫu; tệp thiếu hoặc hỏng thì trả danh sách rỗng."""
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
