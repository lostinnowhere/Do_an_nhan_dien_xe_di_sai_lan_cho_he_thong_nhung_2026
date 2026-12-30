from __future__ import annotations

import json
import queue
import re
import shutil
import threading
import traceback
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .pipeline import JobCancelled, PipelineError, is_stream_source, run_pipeline
from .sources import is_youtube_url

JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")


class JobNotFound(KeyError):
    pass


class JobConflict(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except json.JSONDecodeError:
        return default


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_job(
    job_dir: Path, job: dict[str, Any], settings: Settings, *,
    on_preview: Callable[[bytes], None] | None = None,
) -> dict[str, Any]:
    config = job["config"]
    source = (
        str(job.get("source_ref") or "")
        if job.get("source") == "camera"
        else job_dir / str(config.get("input_name") or "input.mp4")
    )
    return run_pipeline(
        job_dir=job_dir,
        source=source,
        lanes_path=job_dir / "lanes.json",
        weights=settings.weights,
        min_frames=int(config["min_frames"]),
        max_frames=int(config["max_frames"]),
        conf=settings.conf,
        class_vote=settings.class_vote,
        cpu_threads=settings.cpu_threads,
        imgsz=(settings.imgsz, settings.input_width) if settings.input_width else settings.imgsz,
        roi_padding=settings.roi_padding,
        lane_reference=tuple(config["lane_reference"]) if "lane_reference" in config else None,
        device=settings.device,
        evidence_cache_sec=settings.evidence_cache_sec,
        evidence_cache_mib=settings.evidence_cache_mib,
        on_preview=on_preview,
        should_stop=lambda: (job_dir / "cancel").exists(),
    )


class JobManager:
    def __init__(
        self,
        settings: Settings,
        runner: Callable[[Path, dict[str, Any], Settings], dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.runner = runner
        # The single worker replaces this snapshot; slow viewers never queue frames.
        self.preview: tuple[str, bytes] | None = None
        self.runs_dir = settings.runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._recover_stale()
            self._thread = threading.Thread(
                target=self._worker,
                name="lane-web-worker",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        for path in self.runs_dir.glob("*/job.json"):
            if (_read_json(path) or {}).get("status") == "running":
                (path.parent / "cancel").touch()
        self._queue.put(None)
        thread = self._thread
        if thread is not None:
            thread.join(timeout=12)

    def _recover_stale(self) -> None:
        for job_dir in self.runs_dir.iterdir():
            if not job_dir.is_dir():
                continue
            job_path = job_dir / "job.json"
            job = _read_json(job_path)
            if not isinstance(job, dict):
                continue
            if job.get("status") in {"queued", "running", "cancelling"}:
                if job.get("status") == "cancelling":
                    job["status"] = "cancelled"
                    job["error"] = "Người dùng đã dừng."
                else:
                    job["status"] = "error"
                    job["error"] = "Máy chủ đã khởi động lại khi phiên xử lý đang chạy. Hãy chạy lại."
                job["updated_at"] = _now()
                _write_json(job_path, job)

    def create_job(
        self,
        *,
        video_name: str,
        source: str,
        config: dict[str, Any],
        source_ref: str = "",
        lane_reference: tuple[int, int] = (0, 0),
    ) -> dict[str, Any]:
        if source == "camera" and is_youtube_url(source_ref):
            if config.get("use_default_lanes"):
                lane_reference = self.settings.lane_reference_width, self.settings.lane_reference_height
            if min(lane_reference) > 0:
                config = {**config, "lane_reference": list(lane_reference)}
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.runs_dir / job_id
        job_dir.mkdir(parents=False, exist_ok=False)
        job = {
            "id": job_id,
            "status": "queued",
            "source": source,
            "source_ref": source_ref,
            "video_name": video_name,
            "config": config,
            "created_at": _now(),
            "updated_at": _now(),
            "error": None,
        }
        _write_json(job_dir / "job.json", job)
        _write_json(
            job_dir / "progress.json",
            {
                "stage": "queued",
                "percent": 0,
                "message": "Đang chờ xử lý",
                "updated_at": 0,
            },
        )
        return job

    def enqueue(self, job_id: str) -> None:
        if not JOB_ID_RE.fullmatch(job_id):
            raise JobNotFound(job_id)
        if not (self.runs_dir / job_id / "job.json").is_file():
            raise JobNotFound(job_id)
        self._queue.put(job_id)

    def create_sample_job(
        self,
        *,
        lanes: list[dict[str, Any]] | None = None,
        lane_reference: tuple[int, int] = (0, 0),
        min_frames: int | None = None,
        max_frames: int | None = None,
    ) -> dict[str, Any]:
        settings = self.settings
        camera_source = settings.camera_source
        if camera_source:
            source = "camera"
            source_ref = camera_source
            video_name = "camera_stream"
            if not is_stream_source(source_ref):
                raise PipelineError("Biến môi trường WEB_CAMERA_SOURCE phải là địa chỉ rtsp://, rtmp://, http:// hoặc https://")
            if lanes is None and not settings.default_lanes.is_file():
                raise PipelineError("Không có tệp cấu hình làn mẫu (lanes.json)")
        else:
            source = "sample"
            source_ref = str(settings.sample_video)
            video_name = settings.sample_video.name
            if not settings.sample_video.is_file():
                raise PipelineError("Không có video mẫu trong ảnh Docker.")
            if lanes is None and not settings.default_lanes.is_file():
                raise PipelineError("Không có tệp cấu hình làn mẫu (lanes.json)")

        job = self.create_job(
            video_name=video_name,
            source=source,
            source_ref=source_ref,
            lane_reference=lane_reference,
            config={
                "min_frames": int(min_frames if min_frames is not None else settings.min_frames),
                "max_frames": int(max_frames if max_frames is not None else settings.max_frames),
                "use_default_lanes": lanes is None,
            },
        )
        job_dir = self.runs_dir / job["id"]
        try:
            if source == "sample":
                shutil.copy2(settings.sample_video, job_dir / "input.mp4")
            if lanes is None:
                shutil.copy2(settings.default_lanes, job_dir / "lanes.json")
            else:
                (job_dir / "lanes.json").write_text(
                    json.dumps(lanes, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        except OSError as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise PipelineError(f"Không sao chép được video mẫu: {exc}") from exc

        self.enqueue(job["id"])
        return self.get(job["id"])

    def get(self, job_id: str) -> dict[str, Any]:
        if not JOB_ID_RE.fullmatch(job_id):
            raise JobNotFound(job_id)
        job_dir = self.runs_dir / job_id
        job = _read_json(job_dir / "job.json")
        if not isinstance(job, dict):
            raise JobNotFound(job_id)

        result = dict(job)
        result["progress"] = _read_json(
            job_dir / "progress.json",
            {"stage": "queued", "percent": 0, "message": "Đang chờ", "updated_at": 0},
        )

        meta = _read_json(job_dir / "meta.json")
        if isinstance(meta, dict):
            result["video"] = meta.get("video")
            result["settings"] = meta.get("settings")
            result["metrics"] = meta.get("metrics", {})
            result["summary"] = meta.get("summary", [])
            result["events"] = meta.get("events", [])
        else:
            result["metrics"] = {}
            result["summary"] = []
            result["events"] = []

        return result

    def job_dir(self, job_id: str) -> Path:
        if not JOB_ID_RE.fullmatch(job_id):
            raise JobNotFound(job_id)
        path = self.runs_dir / job_id
        if not (path / "job.json").is_file():
            raise JobNotFound(job_id)
        return path

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if job["status"] in {"queued", "running"}:
            raise JobConflict("Không thể xóa phiên xử lý đang chạy")
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job["status"] in {"done", "error", "cancelled"}:
            raise JobConflict("Phiên xử lý đã kết thúc, không thể dừng")
        job_dir = self.job_dir(job_id)
        (job_dir / "cancel").write_text("1", encoding="utf-8")
        if job["status"] == "queued":
            job["status"] = "cancelled"
            job["error"] = "Đã dừng trước khi bắt đầu"
        elif job["status"] == "running":
            job["status"] = "cancelling"
            job["error"] = None
        job["updated_at"] = _now()
        _write_json(job_dir / "job.json", job)
        return self.get(job_id)

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if job_id is None:
                break
            self._run(job_id)

    def _run(self, job_id: str) -> None:
        job_dir = self.runs_dir / job_id
        job_path = job_dir / "job.json"
        job = _read_json(job_path)
        if not isinstance(job, dict) or job.get("status") != "queued":
            return

        job["status"] = "running"
        job["updated_at"] = _now()
        _write_json(job_path, job)

        def publish(jpeg: bytes) -> None:
            self.preview = (job_id, jpeg)

        try:
            if self.runner is None:
                run_job(job_dir, job, self.settings, on_preview=publish)
            else:
                self.runner(job_dir, job, self.settings)
        except JobCancelled:
            job = _read_json(job_path, job)
            job["status"] = "cancelled"
            job["error"] = "Người dùng đã dừng."
            job["updated_at"] = _now()
            _write_json(job_path, job)
        except Exception as exc:  # noqa: BLE001 - mọi lỗi của phiên xử lý đều được ghi vào job.json
            job = _read_json(job_path, job)
            job["status"] = "error"
            job["error"] = str(exc) or exc.__class__.__name__
            job["updated_at"] = _now()
            _write_json(job_path, job)
            (job_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        else:
            job = _read_json(job_path, job)
            job["status"] = "done"
            job["error"] = None
            job["updated_at"] = _now()
            _write_json(job_path, job)
        finally:
            self.preview = None
