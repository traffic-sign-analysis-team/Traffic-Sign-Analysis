"""Comparative experiments for traffic sign detection.

  python experiments.py                              # tuning set: train, first 300 images
  python experiments.py --start 300 --n 400          # held-out evaluation
  python experiments.py --split val --n 100

Outputs: experiments_out/<split>_<start>/results.csv, sources.csv,
         false_positives.jpg, missed.jpg
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

from evaluate import DATASET, load_gt, match, crop_strip
from sign_candidates import SIGN_PARAMS, generate_candidates

# Each experiment changes a single setting relative to the baseline.
EXPERIMENTS = {
    "baseline": {},
    "no_geometric": {"use_geometric": False},
    "no_yellow_boards": {"use_yellow_boards": False},
    "no_green_boards": {"use_green_boards": False},
    "red_S60": {"red_s": 60},
    "red_S100": {"red_s": 100},
    "blue_S120": {"blue_s": 120},
    "blue_S180": {"blue_s": 180},
    "no_white_check": {"red_white_min": 0.0},
    "no_dark_filters": {"red_max_dark": 1.0, "red_min_vmed": 0.0},
    "contain_050": {"contain_thr": 0.50},
    "contain_080": {"contain_thr": 0.80},
}

# Extra verification step: (min inner edge ratio, max green ratio)
VERIFICATION = {
    "verify_light": (0.04, 0.45),
    "verify_medium": (0.08, 0.30),
    "verify_strict": (0.12, 0.20),
}


def verify_candidate(img, det, min_edge, max_green):
    x, y, w, h = det["box"]
    roi = img[max(0, y):y + h, max(0, x):x + w]
    if roi.size == 0:
        return False
    roi = cv2.resize(roi, (64, 64))
    edge_ratio = np.mean(cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 50, 150) > 0)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green_ratio = np.mean((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] > 60))
    return edge_ratio >= min_edge and green_ratio <= max_green


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()

    paths = sorted((DATASET / args.split / "images").glob("*.jpg"))
    random.Random(0).shuffle(paths)   # same order as evaluate.py
    paths = paths[args.start:args.start + args.n]
    if not paths:
        raise SystemExit(f"No images found in: {DATASET / args.split}")

    names = list(EXPERIMENTS) + list(VERIFICATION)
    counts = {k: [0, 0, 0] for k in names}   # tp, det, gt
    sources = {}                             # src -> [tp, fp]
    fp_tiles, fn_tiles = [], []

    for i, path in enumerate(paths, 1):
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(DATASET / args.split / "labels" / (path.stem + ".txt"), w, h)
        results = {k: generate_candidates(img, {**SIGN_PARAMS, **v})[0]
                   for k, v in EXPERIMENTS.items()}
        for k, (min_e, max_g) in VERIFICATION.items():
            results[k] = [d for d in results["baseline"] if verify_candidate(img, d, min_e, max_g)]
        for k, dets in results.items():
            tp, gt_used, det_tp = match(dets, gts, 0.30)
            counts[k][0] += tp
            counts[k][1] += len(dets)
            counts[k][2] += len(gts)
            if k == "baseline":
                for d, ok in zip(dets, det_tp):
                    sources.setdefault(d["src"], [0, 0])[0 if ok else 1] += 1
                fp_tiles += crop_strip(img, [d["box"] for d, ok in zip(dets, det_tp) if not ok])
                fn_tiles += crop_strip(img, [g for (_, g), u in zip(gts, gt_used) if not u])
        if i % 25 == 0:
            print(f"{i}/{len(paths)}")

    out = Path("experiments_out") / f"{args.split}_{args.start}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["experiment", "images", "TP", "FP", "FN", "precision", "recall", "f1"])
        for k in names:
            tp, det, gt = counts[k]
            p = tp / det if det else 0
            r = tp / gt if gt else 0
            f1 = 2 * p * r / (p + r) if p + r else 0
            wr.writerow([k, len(paths), tp, det - tp, gt - tp, f"{p:.3f}", f"{r:.3f}", f"{f1:.3f}"])
            print(f"{k:28s} P={p:.3f} R={r:.3f} F1={f1:.3f} FP={det - tp}")
    with open(out / "sources.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["source", "TP", "FP"])
        wr.writerows([k, *v] for k, v in sources.items())

    for tiles, name in ((fp_tiles, "false_positives.jpg"), (fn_tiles, "missed.jpg")):
        tiles = tiles[:96]
        if tiles:
            while len(tiles) % 12:
                tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out / name), np.vstack(
                [np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles), 12)]))
    print("Saved:", out)


if __name__ == "__main__":
    main()
