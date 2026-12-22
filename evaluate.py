"""Evaluate the classical detector against the YOLO ground-truth labels.

Usage:
    python evaluate.py --split train --n 150 --seed 0 --save 24

Prints precision / recall / F1 and writes visualizations to eval_out/
(green = detection, blue = ground truth, red = false positive).
"""
import argparse
import contextlib
import io
import random
import time
from pathlib import Path

import cv2
import numpy as np

import detection
from template_matching import load_templates

DATASET = Path.home() / ".cache/kagglehub/datasets/barzansaeedpour/traffic-sign-detection/versions/4"


def load_gt(label_path, w, h):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        bw_px, bh_px = bw * w, bh * h
        x = int(round(cx * w - bw_px / 2))
        y = int(round(cy * h - bh_px / 2))
        boxes.append((cls, (x, y, int(round(bw_px)), int(round(bh_px)))))
    return boxes


def match(dets, gts, iou_thr):
    """Greedy matching. Returns (tp, matched_gt_flags, det_is_tp flags)."""
    gt_used = [False] * len(gts)
    det_tp = [False] * len(dets)
    pairs = []
    for i, d in enumerate(dets):
        for j, (_, g) in enumerate(gts):
            pairs.append((detection.calculate_iou(d["box"], g), i, j))
    pairs.sort(reverse=True)
    for iou, i, j in pairs:
        if iou < iou_thr:
            break
        if det_tp[i] or gt_used[j]:
            continue
        det_tp[i] = True
        gt_used[j] = True
    return sum(det_tp), gt_used, det_tp


def draw(image, dets, gts, det_tp, gt_used):
    out = image.copy()
    for (cls, (x, y, w, h)), used in zip(gts, gt_used):
        cv2.rectangle(out, (x - 2, y - 2), (x + w + 2, y + h + 2), (255, 120, 0), 2)
    for d, tp in zip(dets, det_tp):
        x, y, w, h = d["box"]
        col = (0, 255, 0) if tp else (0, 0, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        cv2.putText(out, f'{d["color"][0]}{d["shape"][:3]}', (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return out


def crop_strip(image, boxes, size=72):
    tiles = []
    for (x, y, w, h) in boxes:
        pad = max(w, h) // 2
        x0, y0 = max(0, x - pad), max(0, y - pad)
        crop = image[y0:y + h + pad, x0:x + w + pad]
        if crop.size:
            tiles.append(cv2.resize(crop, (size, size)))
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--start", type=int, default=0, help="skip the first N shuffled images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--save", type=int, default=0, help="number of visualizations to save")
    ap.add_argument("--out", default="eval_out")
    ap.add_argument("--crops", action="store_true", help="save FN / FP crop mosaics")
    ap.add_argument("--set", nargs="*", default=[], help="override SIGN_PARAMS, e.g. use_geometric=False")
    args = ap.parse_args()

    import ast
    from sign_candidates import SIGN_PARAMS
    for kv in args.set:
        k, v = kv.split("=", 1)
        SIGN_PARAMS[k] = ast.literal_eval(v)

    img_dir = DATASET / args.split / "images"
    lbl_dir = DATASET / args.split / "labels"
    paths = sorted(img_dir.glob("*.jpg"))
    random.Random(args.seed).shuffle(paths)
    paths = paths[args.start: args.start + args.n]

    templates = load_templates(detection.PARAMS["templates_dir"])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tot_tp = tot_det = tot_gt = 0
    fn_tiles, fp_tiles = [], []
    sizes_missed, sizes_found = [], []
    t0 = time.time()
    for k, p in enumerate(paths):
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(lbl_dir / (p.stem + ".txt"), w, h)
        with contextlib.redirect_stdout(io.StringIO()):
            dets, _, _ = detection.detect_signs(img, templates=templates)
        tp, gt_used, det_tp = match(dets, gts, args.iou)
        tot_tp += tp
        tot_det += len(dets)
        tot_gt += len(gts)
        for (c, g), u in zip(gts, gt_used):
            (sizes_found if u else sizes_missed).append(max(g[2], g[3]))
        if args.crops:
            fn_tiles += crop_strip(img, [g for (c, g), u in zip(gts, gt_used) if not u])
            fp_tiles += crop_strip(img, [d["box"] for d, t in zip(dets, det_tp) if not t])
        if k < args.save:
            vis = draw(img, dets, gts, det_tp, gt_used)
            scale = 960 / max(w, h)
            if scale < 1:
                vis = cv2.resize(vis, None, fx=scale, fy=scale)
            cv2.imwrite(str(out_dir / f"{k:03d}_{p.stem}.jpg"), vis)

    prec = tot_tp / tot_det if tot_det else 0.0
    rec = tot_tp / tot_gt if tot_gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"images={len(paths)} gt={tot_gt} det={tot_det} tp={tot_tp}")
    print(f"precision={prec:.3f} recall={rec:.3f} f1={f1:.3f}  ({time.time() - t0:.1f}s)")
    if sizes_found:
        print("found sizes median:", int(np.median(sizes_found)))
    if sizes_missed:
        print("missed sizes median:", int(np.median(sizes_missed)),
              "pct<20px:", round(np.mean(np.array(sizes_missed) < 20), 2))

    def mosaic(tiles, name, cols=12):
        if not tiles:
            return
        tiles = tiles[: cols * 10]
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(out_dir / name), np.vstack(rows))

    if args.crops:
        mosaic(fn_tiles, "_missed.jpg")
        mosaic(fp_tiles, "_false_pos.jpg")


if __name__ == "__main__":
    main()
