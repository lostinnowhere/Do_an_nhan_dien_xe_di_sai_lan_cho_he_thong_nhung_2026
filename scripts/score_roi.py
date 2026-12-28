"""Đối chiếu các mã theo dõi (track) với mẫu điểm dương (vị trí có xe) đã đánh dấu trên video gốc."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import pandas as pd


def score(probes, tracks):
    identities = defaultdict(list)
    hits = Counter()
    misses = []
    for row in probes.itertuples(index=False):
        # Khoảng đệm 3 điểm ảnh cho nhãn điểm thủ công. Không suy diễn dương tính giả (FP) hay độ chính xác trung bình (AP) từ mẫu dương.
        candidates = tracks[(tracks.frame == row.frame) & (tracks.class_name == row.class_name)
                            & (tracks.lane_name != "unknown")
                            & (tracks.x1 - 3 <= row.x) & (tracks.x2 + 3 >= row.x)
                            & (tracks.y1 - 3 <= row.y) & (tracks.y2 + 3 >= row.y)]
        if candidates.empty:
            misses.append({"frame": row.frame, "vehicle": row.vehicle})
            continue
        index = ((candidates.center_x - row.x)**2 + (candidates.center_y - row.y)**2).idxmin()
        identities[row.vehicle].append(int(candidates.loc[index, "track_id"]))
        hits[row.class_name] += 1
    counts = probes.class_name.value_counts()
    return {
        "hits": len(probes) - len(misses), "samples": len(probes), "misses": misses,
        "per_class": {name: {"hits": hits[name], "samples": int(n)} for name, n in counts.items()},
        "sampled_id_changes": sum(sum(a != b for a, b in pairwise(ids)) for ids in identities.values()),
        "ids_by_vehicle": dict(identities),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", type=Path, default=Path("results/fix3/roi_probe_points.csv"))
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    probes = pd.read_csv(args.probes)
    scores = {}
    for run in args.runs:
        for path in sorted(run.glob("*/tracks.csv")):
            scores[str(path.parent)] = score(probes, pd.read_csv(path))
    print(json.dumps(scores, indent=2))
