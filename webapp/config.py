from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    root: Path
    runs_dir: Path
    weights: Path
    sample_video: Path
    default_lanes: Path
    max_upload_mb: int = 200
    max_frames: int = 0
    min_frames: int = 10
    conf: float = 0.20
    imgsz: int = 640
    device: str = "auto"
    lane_reference_width: int = 640
    lane_reference_height: int = 360
    camera_source: str = ""
    sources_file: Path | None = None
    live_timeout: int = 25
    roi_padding: float = 0.05
    input_width: int | None = None
    evidence_cache_sec: int = 60
    evidence_cache_mib: int = 12288
    class_vote: bool = False
    cpu_threads: int | None = None

    @classmethod
    def from_env(cls) -> Settings:
        root = Path(os.environ.get("WEB_ROOT", ROOT)).resolve()
        return cls(
            root=root,
            runs_dir=Path(os.environ.get("WEB_RUNS_DIR", root / "web_runs")).resolve(),
            weights=Path(
                os.environ.get("WEB_WEIGHTS", root / "models" / "yolo11n_6c_ft.pt")
            ).resolve(),
            sample_video=Path(
                os.environ.get("WEB_SAMPLE_VIDEO", root / "samples" / "20221003-115037.mp4")
            ).resolve(),
            default_lanes=Path(
                os.environ.get("WEB_DEFAULT_LANES", root / "samples" / "lanes.json")
            ).resolve(),
            max_upload_mb=max(1, _env_int("WEB_MAX_UPLOAD_MB", 200)),
            max_frames=max(0, _env_int("WEB_MAX_FRAMES", 0)),
            min_frames=max(1, _env_int("WEB_MIN_FRAMES", 10)),
            conf=min(0.99, max(0.01, _env_float("WEB_CONF", 0.20))),
            imgsz=max(320, _env_int("WEB_IMGSZ", 640)),
            input_width=_env_int("WEB_INPUT_WIDTH", 0) or None,
            roi_padding=(_env_float("WEB_ROI_PADDING", 0.05)
                         if os.environ.get("WEB_ROI_PADDING") else 0.05),
            device=os.environ.get("WEB_DEVICE", "auto"),
            lane_reference_width=max(1, _env_int("WEB_LANE_REF_WIDTH", 640)),
            lane_reference_height=max(1, _env_int("WEB_LANE_REF_HEIGHT", 360)),
            camera_source=os.environ.get("WEB_CAMERA_SOURCE", "") or "",
            sources_file=Path(
                os.environ.get("WEB_SOURCES_FILE", root / "samples" / "sample_sources.json")
            ).resolve(),
            live_timeout=max(5, _env_int("WEB_LIVE_TIMEOUT", 25)),
            class_vote=os.environ.get("WEB_CLASS_VOTE") == "1",
            cpu_threads=min(64, max(0, _env_int("WEB_CPU_THREADS", 0))) or None,
            evidence_cache_sec=max(1, _env_int("WEB_EVIDENCE_CACHE_SEC", cls.evidence_cache_sec)),
            evidence_cache_mib=max(1, _env_int("WEB_EVIDENCE_CACHE_MIB", cls.evidence_cache_mib)),
        )
