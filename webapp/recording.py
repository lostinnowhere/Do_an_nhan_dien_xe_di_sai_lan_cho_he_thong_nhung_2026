"""Progressive results for finite videos. Keep every frame and the file-specific lane rules."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2

from .pipeline import (
    RIGHT_DIRECTION_LANES,
    _annotate_frame,
    _atomic_json,
    _clip_writer,
    _publish_clip,
    _safe_stem,
    direction_threshold,
    lane_for_point,
    prepare_lanes,
    violation_label,
    write_progress,
)


class RecordedOutput:
    def __init__(self, root, lanes, info, min_frames, total, started, on_preview):
        self.root, self.lanes, self.info = root, lanes, info
        self.prepared = prepare_lanes(lanes)
        self.rules = {lane["name"]: lane.get("allowed_classes") for lane in lanes}
        self.threshold = direction_threshold(info["height"])
        self.min_frames, self.total, self.started = min_frames, total, started
        self.on_preview = on_preview
        self.last_report = 0.
        self.active, self.ordinals = {}, Counter()
        self.events, self.exports = [], deque()
        self.tracks = set()
        self.frame = self.detections = 0
        self.clips_sec = 0.

    def __enter__(self):
        for name in ("clips", "thumbs"):
            (self.root / name).mkdir(exist_ok=True)
        # Keep unfinished and rejected sequences outside the publicly served folders.
        self.temp = TemporaryDirectory(dir=self.root)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recording-clip")
        return self

    def __exit__(self, *exc):
        for run in self.active.values():
            run["writer"].release()
        self.active.clear()
        self.pool.shutdown(wait=True)
        self.temp.cleanup()
        if exc[0] and self.frame:
            self._collect()
            self._report()

    def _start(self, row, lane, label):
        track, cls = row["track_id"], row["class_name"]
        number = self.ordinals[track] + 1
        stem = _safe_stem(track, cls, "wrong_lane", number)
        tmp = Path(self.temp.name) / f"{stem}.mp4"
        size = self.info["width"], self.info["height"]
        event = {
            "id": stem, "track_id": track, "class_name": cls, "violation_type": "wrong_lane",
            "label": label, "lane": lane, "event": number, "first_frame": self.frame,
            "frames": 0, "evidence": "pending", "provisional": True,
        }
        run = {"event": event, "tmp": tmp, "first_y": row["bottom_y"], "marked": False,
               "writer": _clip_writer(tmp, self.info["fps"], size)}
        self.active[track] = run
        return run

    def _close(self, track):
        """Discard a rejected sequence or enqueue its completed clip for export."""
        run = self.active.pop(track)
        run["writer"].release()
        event, tmp = run["event"], run["tmp"]
        thumb = tmp.with_suffix(".jpg")
        if not run["marked"]:
            tmp.unlink(missing_ok=True)
            thumb.unlink(missing_ok=True)
            return False
        self.ordinals[track] += 1
        event["provisional"] = False
        self.events.append(event)
        if thumb.exists():
            thumb.replace(self.root / "thumbs" / thumb.name)
            event["thumbnail"] = thumb.name
        final = self.root / "clips" / tmp.name
        self.exports.append((event, final.name, self.pool.submit(self._export, tmp, final)))
        return True

    @staticmethod
    def _export(tmp, final):
        started = perf_counter()
        try:
            encoded = _publish_clip(tmp, final)
        except (OSError, cv2.error):
            # Retain the event and its CSV rows even if the video cannot be saved.
            encoded = 0
        return encoded, perf_counter() - started

    def _collect(self, wait=False):
        changed = False
        while self.exports and (wait or self.exports[0][2].done()):
            event, filename, future = self.exports.popleft()
            encoded, duration = future.result()
            self.clips_sec += duration
            incomplete = encoded != event["frames"]
            event.update(clip=filename if encoded else None, encoded=encoded, incomplete=incomplete,
                         evidence="failed" if not encoded else "partial" if incomplete else "ready")
            changed = True
            wait = False
        return changed

    def update(self, frame, image, rows):
        self.frame = frame
        self.detections += len(rows)
        present = {r["track_id"] for r in rows}
        self.tracks.update(present)
        changed = self._collect()
        for track in self.active.keys() - present:
            changed |= self._close(track)
        for row in rows:
            track, cls = row["track_id"], row["class_name"]
            lane = lane_for_point(row["bottom_x"], row["bottom_y"], self.prepared)
            run = self.active.get(track)
            if run and (run["event"]["lane"] != lane or run["event"]["class_name"] != cls
                        or run["event"]["last_frame"] != frame - 1):
                changed |= self._close(track)
                run = None
            if run is None:
                label = violation_label(cls, lane, self.rules.get(lane)) if lane in RIGHT_DIRECTION_LANES else ""
                if not label:
                    continue
                run = self._start(row, lane, label)
            event = run["event"]
            annotated = _annotate_frame(image.copy(), self.lanes, row, track, cls, "wrong_lane", event["event"])
            if not event["frames"]:
                cv2.imwrite(str(run["tmp"].with_suffix(".jpg")), annotated)
            run["writer"].write(annotated)
            event.update(last_frame=frame, frames=event["frames"] + 1)
            # The final displacement can still shrink if a vehicle turns around.
            marked = event["frames"] >= self.min_frames and run["first_y"] - row["bottom_y"] > self.threshold
            changed |= marked != run["marked"]
            run["marked"] = marked

        now = perf_counter()
        if self.on_preview:
            marked = {key for key, run in self.active.items() if run["marked"]}
            self.on_preview(image, rows, marked)
        if changed or frame == 1 or now - self.last_report >= .75:
            self._report()
            label = f"{frame}/{self.total}" if self.total else str(frame)
            percent = 5 + 85 * min(1, frame / self.total) if self.total else 5
            write_progress(self.root, "tracking", percent, f"Đang theo dõi khung hình {label}", frame=frame)

    def clip_metrics(self):
        return {
            "violation_events": len(self.events), "clips": sum(bool(e.get("clip")) for e in self.events),
            "failed_clips": sum(e["evidence"] == "failed" for e in self.events),
            "dropped_evidence_total": sum(max(0, e["frames"] - e["encoded"]) for e in self.events if "encoded" in e),
            "clips_sec": self.clips_sec,
        }

    def _report(self):
        self.last_report = perf_counter()
        seconds = max(self.last_report - self.started, 1e-6)
        events = self.events + [run["event"] for run in self.active.values() if run["marked"]]
        groups = {}
        for event in events:
            key = event["track_id"], event["class_name"]
            group = groups.setdefault(key, {
                "track_id": key[0], "class_name": key[1], "first_frame": event["first_frame"],
                "violation_type": event["violation_type"], "violation_frames": 0, "violation_runs": 0,
                "lanes_used": set(), "violation_label": set(),
            })
            group["last_frame"] = event["last_frame"]
            group["violation_frames"] += event["frames"]
            group["violation_runs"] += 1
            group["lanes_used"].add(event["lane"])
            group["violation_label"].add(event["label"])
        for group in groups.values():
            group["lanes_used"] = ",".join(sorted(group["lanes_used"]))
            group["violation_label"] = " · ".join(sorted(group["violation_label"]))
        metrics = self.clip_metrics()
        metrics.update(frames_processed=self.frame, tracks=len(self.tracks), detections=self.detections,
                       elapsed_sec=seconds, end_to_end_fps=self.frame / seconds, violation_events=len(events),
                       provisional_events=len(events) - len(self.events),
                       violation_tracks=len({e["track_id"] for e in events}),
                       violation_frames=sum(e["frames"] for e in events))
        _atomic_json(self.root / "meta.json", {
            "video": {**self.info, "is_live": False, "frames_processed": self.frame},
            "metrics": metrics, "summary": list(groups.values()), "events": events,
        })

    def finish(self, check_stop):
        for track in list(self.active):
            self._close(track)
        self._report()
        while self.exports:
            check_stop()
            write_progress(self.root, "clips", 94, f"Đang xuất {len(self.exports)} đoạn video", frame=self.frame)
            self._collect(wait=True)
            self._report()
