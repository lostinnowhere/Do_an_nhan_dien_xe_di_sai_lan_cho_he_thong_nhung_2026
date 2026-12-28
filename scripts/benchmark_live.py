"""Chạy luồng sản xuất với tệp phát lại theo mốc thời gian trình chiếu (PTS) hoặc camera mẫu."""

import argparse
import json
import resource
import time
from pathlib import Path

from webapp.live import run_live
from webapp.pipeline import JobCancelled, load_lanes

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--replay", type=Path)
    kind.add_argument("--camera", action="store_true")
    parser.add_argument("--lanes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--margin", type=float)
    parser.add_argument("--seconds", type=float, default=125)
    parser.add_argument("--conf", type=float, default=.25)
    args = parser.parse_args()
    if args.replay and not args.replay.is_file():
        parser.error("Không có tệp phát lại")
    source = (args.replay or
              json.loads(Path("samples/sample_sources.json").read_text())[0]["url"])
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()

    def stop():
        if time.perf_counter() - start > args.seconds:
            raise JobCancelled("Hết cửa sổ đo")

    try:
        run_live(args.out, source, load_lanes(args.lanes), weights=Path("models/yolo11n_6c_ft.pt"),
                 device="cuda:0", conf=args.conf, imgsz=640, roi_padding=args.margin,
                 min_frames=10, max_frames=0, check_stop=stop, paced=bool(args.replay))
    except JobCancelled:
        pass
    meta = json.loads((args.out / "meta.json").read_text())
    print(json.dumps({"peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      **meta["metrics"]}, indent=2))
