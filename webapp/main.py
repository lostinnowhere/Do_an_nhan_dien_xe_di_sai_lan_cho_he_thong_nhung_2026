from __future__ import annotations

import asyncio
import json
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .jobs import JobConflict, JobManager, JobNotFound
from .pipeline import (
    TRAPEZOID_FRACTIONS,
    VIDEO_EXTENSIONS,
    PipelineError,
    is_stream_source,
    load_lanes,
    probe_video,
    resolve_media_source,
    scale_lanes,
    validate_lanes,
)
from .sources import check_live_status, load_sample_sources

STATIC_DIR = Path(__file__).resolve().parent / "static"
CLIP_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}\.mp4$")
IMAGE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}\.jpg$")


def _display_name(name: str | None) -> str:
    clean = Path(name or "video.mp4").name
    clean = re.sub(r"[\x00-\x1f]", "", clean).strip()
    return clean[:120] or "video.mp4"


def _safe_upload_name(name: str | None) -> str:
    return _display_name(name)


async def _save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> int:
    total = 0
    with destination.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Video vượt quá giới hạn {max_bytes // (1024 * 1024)} MB",
                )
            handle.write(chunk)
    if total == 0:
        raise HTTPException(status_code=400, detail="Tệp video rỗng")
    return total


def _job_payload(job: dict[str, Any]) -> dict[str, Any]:
    job_id = job["id"]
    result = dict(job)
    result["downloads"] = {
        "summary": f"/api/jobs/{job_id}/summary.csv",
        "detail": f"/api/jobs/{job_id}/detail.csv",
    }
    events = []
    for event in result.get("events", []):
        item = dict(event)
        if item.get("clip"):
            item["clip_url"] = f"/api/jobs/{job_id}/clips/{quote(item['clip'])}"
        if item.get("thumbnail"):
            item["thumbnail_url"] = f"/api/jobs/{job_id}/thumbs/{quote(item['thumbnail'])}"
        events.append(item)
    result["events"] = events
    return result


def _get_job(manager: JobManager, job_id: str) -> dict[str, Any]:
    try:
        return manager.get(job_id)
    except JobNotFound as exc:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên xử lý") from exc


def _get_done_job(manager: JobManager, job_id: str) -> dict[str, Any]:
    job = _get_job(manager, job_id)
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail="Phiên xử lý chưa hoàn tất")
    return job


def _job_file(
    manager: JobManager, job_id: str, filename: str, pattern: re.Pattern[str], subdir: str
) -> Path:
    if not pattern.fullmatch(filename):
        raise HTTPException(status_code=404, detail="Tệp không hợp lệ")
    path = manager.job_dir(job_id) / subdir / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp")
    return path


def _parse_lanes_json(raw: str) -> list[dict[str, Any]] | None:
    text = raw.strip()
    if not text:
        return None
    try:
        return validate_lanes(json.loads(text))
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400, detail=f"Dữ liệu làn trong trường lanes_json không phải JSON hợp lệ: {exc}"
        ) from exc


def _maybe_scale_lanes(
    lanes: list[dict[str, Any]],
    lanes_width: int,
    lanes_height: int,
    target_width: int,
    target_height: int,
) -> list[dict[str, Any]]:
    if lanes_width <= 0 or lanes_height <= 0:
        return lanes
    if lanes_width == target_width and lanes_height == target_height:
        return lanes
    return scale_lanes(lanes, lanes_width, lanes_height, target_width, target_height)


def _validate_min_frames(value: int) -> int:
    if not 3 <= int(value) <= 300:
        raise HTTPException(status_code=400, detail="Số khung hình liên tiếp tối thiểu (min_frames) phải từ 3 đến 300")
    return int(value)


def _resolve_max_frames(value: int, min_frames: int, settings: Settings) -> int:
    requested = int(value or 0)
    if requested < 0:
        raise HTTPException(status_code=400, detail="Số khung hình tối đa (max_frames) phải bằng 0 hoặc là số dương")
    if requested == 0:
        return 0
    if settings.max_frames > 0:
        requested = min(requested, settings.max_frames)
    if requested < min_frames:
        raise HTTPException(
            status_code=400,
            detail="Số khung hình tối đa (max_frames) phải bằng 0 để không giới hạn hoặc không nhỏ hơn số khung hình tối thiểu (min_frames)",
        )
    return requested


def create_app(
    settings: Settings | None = None,
    runner: Any | None = None,
    start_worker: bool = True,
) -> FastAPI:
    settings = settings or Settings.from_env()
    manager = JobManager(settings, runner=runner)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_worker:
            manager.start()
        try:
            yield
        finally:
            if start_worker:
                manager.stop()

    app = FastAPI(
        title="LaneGuard",
        version="0.2.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.manager = manager

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
            frame_src = "https://www.youtube.com" if path == "/" else "'none'"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self'; "
                f"frame-src {frame_src}; object-src 'none'; base-uri 'none'; "
                "frame-ancestors 'none'; form-action 'self'; upgrade-insecure-requests"
            )
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.svg")
    async def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/sample-video")
    async def sample_video() -> FileResponse:
        if not settings.sample_video.is_file():
            raise HTTPException(status_code=404, detail="Không có video mẫu")
        return FileResponse(settings.sample_video, media_type="video/mp4")

    @app.get("/api/config")
    async def api_config() -> dict[str, Any]:
        reference_lanes: list[dict[str, Any]] = []
        try:
            reference_lanes = load_lanes(settings.default_lanes)
        except PipelineError:
            pass
        return {
            "sample_available": settings.sample_video.is_file()
            and settings.default_lanes.is_file()
            and settings.weights.is_file(),
            "sample_name": settings.sample_video.name,
            "weights": settings.weights.name,
            "camera_source": settings.camera_source or None,
            "max_upload_mb": settings.max_upload_mb,
            "default_max_frames": settings.max_frames,
            "min_frames": settings.min_frames,
            "lane_reference": [
                settings.lane_reference_width,
                settings.lane_reference_height,
            ],
            "trapezoid_fractions": [list(point) for point in TRAPEZOID_FRACTIONS],
            "reference_lanes": reference_lanes,
            "lanes": [lane["name"] for lane in reference_lanes],
        }

    @app.get("/api/sources")
    async def api_sources() -> dict[str, Any]:
        sources = (
            load_sample_sources(settings.sources_file)
            if settings.sources_file is not None
            else []
        )
        return {"sources": sources}

    @app.get("/api/live-status")
    async def api_live_status(url: str) -> dict[str, Any]:
        sources = (
            load_sample_sources(settings.sources_file)
            if settings.sources_file is not None
            else []
        )
        allowed = {item["url"] for item in sources}
        if settings.camera_source:
            allowed.add(settings.camera_source)
        if str(url).strip() not in allowed:
            raise HTTPException(
                status_code=400,
                detail="Địa chỉ nguồn không nằm trong danh sách camera được cấu hình",
            )
        return await asyncio.to_thread(
            check_live_status, str(url).strip(), settings.live_timeout
        )

    @app.post("/api/jobs/sample", status_code=202)
    async def create_sample_job(
        lanes_json: str = Form(""),
        lanes_width: int = Form(0),
        lanes_height: int = Form(0),
        min_frames: int = Form(0),
        max_frames: int = Form(0),
    ) -> dict[str, Any]:
        custom_lanes = _parse_lanes_json(lanes_json)
        requested_min = _validate_min_frames(min_frames) if int(min_frames) else None
        effective_min = requested_min if requested_min is not None else settings.min_frames
        requested_max = _resolve_max_frames(max_frames, effective_min, settings)

        if (
            custom_lanes is not None
            and lanes_width > 0
            and lanes_height > 0
            and not settings.camera_source
            and settings.sample_video.is_file()
        ):
            try:
                info = probe_video(settings.sample_video)
                custom_lanes = _maybe_scale_lanes(
                    custom_lanes,
                    int(lanes_width),
                    int(lanes_height),
                    int(info["width"]),
                    int(info["height"]),
                )
            except PipelineError:
                pass

        try:
            job = manager.create_sample_job(
                lanes=custom_lanes,
                lane_reference=(lanes_width, lanes_height),
                min_frames=requested_min,
                max_frames=requested_max,
            )
        except PipelineError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return _job_payload(job)

    @app.post("/api/jobs", status_code=202)
    async def create_job(
        video: UploadFile | None = File(None),  # noqa: B008 - mẫu phụ thuộc của FastAPI
        source: str = Form(""),
        lanes_json: str = Form(""),
        lanes_width: int = Form(0),
        lanes_height: int = Form(0),
        min_frames: int = Form(10),
        max_frames: int = Form(0),
    ) -> dict[str, Any]:
        camera_source = source.strip()
        camera_mode = bool(camera_source)
        if camera_mode and not is_stream_source(camera_source):
            raise HTTPException(
                status_code=400,
                detail="Nguồn (trường source) phải là địa chỉ RTSP, RTMP, HTTP hoặc HTTPS",
            )

        if camera_mode:
            filename = "camera_stream"
        elif video is None:
            raise HTTPException(
                status_code=400,
                detail="Cần tải video lên hoặc cung cấp địa chỉ camera trong trường source (RTSP, RTMP, HTTP hoặc HTTPS).",
            )
        else:
            filename = _safe_upload_name(video.filename)
            if Path(filename).suffix.lower() not in VIDEO_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail="Chỉ nhận video MP4, AVI, MOV, MKV hoặc WEBM",
                )

        min_frames_value = _validate_min_frames(min_frames)
        # 0 = không giới hạn (nguồn trực tiếp chạy đến khi bấm Dừng hoặc đóng trang).
        requested_max = _resolve_max_frames(max_frames, min_frames_value, settings)

        custom_lanes = _parse_lanes_json(lanes_json)

        job = manager.create_job(
            video_name=filename,
            source="camera" if camera_mode else "upload",
            source_ref=camera_source,
            lane_reference=(lanes_width, lanes_height),
            config={
                "min_frames": min_frames_value,
                "max_frames": requested_max,
                "use_default_lanes": custom_lanes is None,
                **(
                    {}
                    if camera_mode
                    else {"input_name": f"input{Path(filename).suffix.lower() or '.mp4'}"}
                ),
            },
        )
        job_dir = settings.runs_dir / job["id"]

        try:
            if "lane_reference" in job["config"]:
                # Tránh mở thử một luồng khác trước khi chọn độ phân giải theo làn.
                width, height = job["config"]["lane_reference"]
                info = {"width": width, "height": height}
            elif camera_mode:
                info = probe_video(resolve_media_source(camera_source))
            else:
                assert video is not None
                video_path = job_dir / job["config"]["input_name"]
                await _save_upload(
                    video,
                    video_path,
                    settings.max_upload_mb * 1024 * 1024,
                )
                info = probe_video(video_path)

            if custom_lanes is not None:
                lanes = _maybe_scale_lanes(
                    custom_lanes,
                    int(lanes_width),
                    int(lanes_height),
                    int(info["width"]),
                    int(info["height"]),
                )
            else:
                if not settings.default_lanes.is_file():
                    raise HTTPException(status_code=503, detail="Không có tệp cấu hình làn mẫu (lanes.json)")
                lanes = load_lanes(settings.default_lanes)
                lanes = scale_lanes(
                    lanes,
                    settings.lane_reference_width,
                    settings.lane_reference_height,
                    int(info["width"]),
                    int(info["height"]),
                )

            (job_dir / "lanes.json").write_text(
                json.dumps(lanes, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except HTTPException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except PipelineError as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Không đọc được video: {exc}") from exc

        manager.enqueue(job["id"])
        return _job_payload(manager.get(job["id"]))

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        result = _job_payload(_get_job(manager, job_id))
        preview = manager.preview
        if result["status"] == "running" and preview and preview[0] == job_id:
            result["preview_url"] = f"/api/jobs/{job_id}/preview.mjpg"
        return result

    @app.get("/api/jobs/{job_id}/preview.mjpg")
    async def preview_video(job_id: str) -> StreamingResponse:
        current = manager.preview
        if not current or current[0] != job_id:
            raise HTTPException(status_code=404, detail="Chưa có hình ảnh đang phân tích")

        async def frames():
            previous = None
            while (snapshot := manager.preview) and snapshot[0] == job_id:
                if snapshot is not previous:
                    jpeg = snapshot[1]
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    previous = snapshot
                await asyncio.sleep(1 / 60)
            yield b"--frame--\r\n"

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"X-Accel-Buffering": "no"})

    @app.delete("/api/jobs/{job_id}", status_code=204)
    async def delete_job(job_id: str) -> None:
        try:
            manager.delete(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên xử lý") from exc
        except JobConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/cancel", status_code=202)
    async def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            job = manager.cancel(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên xử lý") from exc
        except JobConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _job_payload(job)

    @app.get("/api/jobs/{job_id}/summary.csv")
    async def summary_csv(job_id: str) -> FileResponse:
        _get_done_job(manager, job_id)
        path = manager.job_dir(job_id) / "traffic_violations_summary.csv"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Không có tệp tổng hợp summary.csv")
        return FileResponse(
            path, media_type="text/csv", filename="traffic_violations_summary.csv"
        )

    @app.get("/api/jobs/{job_id}/detail.csv")
    async def detail_csv(job_id: str) -> FileResponse:
        _get_done_job(manager, job_id)
        path = manager.job_dir(job_id) / "traffic_violations_detail.csv"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Không có tệp chi tiết detail.csv")
        return FileResponse(
            path, media_type="text/csv", filename="traffic_violations_detail.csv"
        )

    # Đoạn video và ảnh thu nhỏ được trả ngay khi phiên xử lý còn chạy nên không
    # yêu cầu trạng thái done; chỉ kiểm tra phiên xử lý tồn tại và tệp đã ghi xong.
    @app.get("/api/jobs/{job_id}/clips/{filename}")
    async def clip(job_id: str, filename: str) -> FileResponse:
        _get_job(manager, job_id)
        path = _job_file(manager, job_id, filename, CLIP_RE, "clips")
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/jobs/{job_id}/thumbs/{filename}")
    async def thumbnail(job_id: str, filename: str) -> FileResponse:
        _get_job(manager, job_id)
        path = _job_file(manager, job_id, filename, IMAGE_RE, "thumbs")
        return FileResponse(path, media_type="image/jpeg")

    @app.exception_handler(PipelineError)
    async def pipeline_error(_: Request, exc: PipelineError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    return app


app = create_app()
