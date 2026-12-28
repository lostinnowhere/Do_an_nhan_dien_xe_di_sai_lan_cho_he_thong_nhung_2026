"""Lấy mẫu lại theo ảnh có ghép cặp (bootstrap) cho F1/MAPE vận hành; khoảng tin cậy Wilson cho mẫu ROI thủ công."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path("results/fix3")
CASES = ("base_int8", "ft1_int8", "ft1_fp32", "D_int8", "D_fp32",
         "E_int8", "E_fp32", "ft1_static17", "ft1_mixed")
SEED, SAMPLES = 20261227, 20000


def metrics(tp, fp, fn, gt, pred):
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    nz = gt > 0
    mape = np.mean(np.abs(pred[nz] - gt[nz]) / gt[nz])
    return np.array([p, r, f1, mape])


def bootstrap(data, weights):
    values = np.empty((len(weights), 4), dtype=np.float64)
    for start in range(0, len(weights), 256):
        stop = min(start + 256, len(weights))
        # Số lần lặp lại của từng ảnh tránh phải tạo mảng [lần_rút, ảnh, lớp, số_đếm] đầy đủ.
        by_class = np.einsum("bi,icq->bcq", weights[start:stop], data, optimize=True)
        tp, fp, fn = (by_class[..., i].sum(axis=1) for i in range(3))
        p = tp / np.maximum(1, tp + fp)
        r = tp / np.maximum(1, tp + fn)
        f1 = 2 * p * r / np.maximum(1e-12, p + r)
        gt = by_class[..., 3]
        errors = np.abs((by_class[..., 0] + by_class[..., 1]) - gt) / np.maximum(1, gt)
        mape = np.where(gt > 0, errors, 0).sum(axis=1) / np.maximum(1, (gt > 0).sum(axis=1))
        values[start:stop] = np.column_stack((p, r, f1, mape))
    return values


def main():
    rng = np.random.default_rng(SEED)
    loaded = {}
    for name in CASES:
        data = json.loads((ROOT / "uncertainty_raw" / f"{name}.json").read_text())
        op = data["op_metrics"]
        rows = op["per_image"]
        if len(rows) != 1053:
            raise ValueError(f"{name}: validation image count mismatch: {len(rows)}")
        matrix = np.zeros((len(rows), 6, 4), dtype=np.int64)
        for i, image in enumerate(rows):
            for class_id, counts in image.items():
                matrix[i, int(class_id)] = counts
        loaded[name] = matrix
    weights = rng.multinomial(1053, np.full(1053, 1 / 1053), size=SAMPLES).astype(np.uint16)
    sampled = {name: bootstrap(data, weights) for name, data in loaded.items()}
    summary, pairs = {}, {}
    for name, values in sampled.items():
        point = metrics(*(loaded[name][..., j].sum() for j in (0, 1, 2)),
                        loaded[name][..., 3].sum(axis=0),
                        (loaded[name][..., 0] + loaded[name][..., 1]).sum(axis=0))
        summary[name] = {
            key: {"estimate": round(float(point[i]), 5),
                  "ci95": [round(float(x), 5) for x in np.quantile(values[:, i], [.025, .975])]}
            for i, key in enumerate(("precision", "recall", "f1", "mape_macro_classes"))
        }
    for a, b in (("D_int8", "ft1_int8"), ("E_int8", "ft1_int8"),
                 ("D_int8", "ft1_fp32"), ("ft1_mixed", "ft1_int8")):
        delta = sampled[a] - sampled[b]
        pairs[f"{a}-minus-{b}"] = {
            key: {"median": round(float(np.median(delta[:, i])), 5),
                  "ci95": [round(float(x), 5) for x in np.quantile(delta[:, i], [.025, .975])],
                  "probability_positive": round(float(np.mean(delta[:, i] > 0)), 4)}
            for i, key in enumerate(("precision", "recall", "f1", "mape_macro_classes"))
        }

    roi = json.loads((ROOT / "roi_points_scores.json").read_text())
    roi_ci = {}
    for run, result in roi.items():
        k, n = result["hits"], result["samples"]
        tail = (1 - .95) / 2
        low = beta.ppf(tail, k, n - k + 1) if k else 0.
        high = beta.ppf(1 - tail, k + 1, n - k) if k < n else 1.
        roi_ci[run] = {"hits": k, "n": n, "rate": round(k / n, 4),
                       "clopper_pearson95": [round(float(low), 4), round(float(high), 4)],
                       "interpretation": "probe recall only; selected positive points, not random sample"}

    measure = json.loads((ROOT / "roi_measurements.json").read_text())
    groups = {}
    for row in measure:
        groups.setdefault(row["name"], []).append(row)
    fps = {name: {"n": len(items),
                  "track_fps": [round(float(x["track_fps"]), 3) for x in items],
                  "e2e_fps": [round(float(x["e2e_fps"]), 3) for x in items],
                  "e2e_range": [round(float(min(x["e2e_fps"] for x in items)), 3),
                                round(float(max(x["e2e_fps"] for x in items)), 3)],
                  "note": "3 runs; min/max reported, not a population confidence interval"}
           for name, items in groups.items()}
    result = {
        "protocol": {
            "resampling_unit": "paired validation image; same sampled image indices for all models",
            "images": 1053, "seed": SEED, "bootstrap_draws": SAMPLES,
            "operating_point": "conf 0.25; NMS IoU 0.7; greedy match IoU 0.5",
            "mape": "macro mean of per-class absolute count error",
            "delta_sign": "candidate minus reference; negative MAPE is an improvement",
            "not_estimated": ["mAP confidence intervals", "violation event precision/recall/F1",
                              "domain generalization", "camera live-rate population interval"],
        },
        "validation": summary, "paired_differences": pairs,
        "roi_manual_positive_probes": roi_ci, "roi_fps_repeated_runs": fps,
        "live_single_windows": {
            "camera_hls": {"processed_fps": 29.494, "decoded_fps": 30.531,
                           "internal_queue_p95_ms": 135.119, "n_windows": 1,
                           "ci95": None, "note": "one 123 s session; not a confidence interval"},
        },
    }
    (ROOT / "uncertainty.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"validation": summary, "paired_differences": pairs,
                      "roi_probe": roi_ci, "roi_fps": fps}, indent=2))


if __name__ == "__main__":
    main()
