"""Stage 1 - candidate (region proposal) generation.

Finds image regions that *could* be traffic signs using colour and shape
only. No accept / reject decision about "is this really a sign" is made
here; that is the job of the verification and classification stage in
verification.py.

Tuned on barzansaeedpour/traffic-sign-detection (Iranian road signs, dashcam
frames). Statistics measured on the labelled boxes:
  * images are 1280x720 or 3856x2764 -> everything is processed at a fixed
    working width so pixel thresholds mean the same thing on both.
  * red with S>=80 & V>=70 is ~400x more frequent inside signs than in the
    background (brown soil / dashboard are rejected); blue only separates
    from the sky with S>=150.
  * free-standing yellow blobs were never signs (sand, barriers, tunnel
    lamps) but yellow / green roadside boards carry signs -> look *inside*.
  * back-lit signs lose their colour -> extra geometric (edge) source.
  * sign centres lie in the 25%-60% vertical band; the bottom of the frame
    is the car dashboard.

Pipeline:  generate_candidates -> verification.verify_and_classify -> NMS
"""
import cv2
import numpy as np

from shape_analysis import identify_shape, refine_red_shape

SIGN_PARAMS = {
    "work_width": 1280,
    "max_center_y": 0.72,      # ignore dashboard / road surface
    "min_side": 12,
    "max_side": 260,
    "min_aspect": 0.45,
    "max_aspect": 2.2,
    # colour thresholds (OpenCV HSV, H in 0..179)
    "red_h_low": 13, "red_h_high": 165, "red_s": 80, "red_v": 70,
    "blue_h": (100, 128), "blue_s": 150, "blue_v": 70,
    "yellow_h": (17, 34), "yellow_s": 120, "yellow_v": 120,
    # candidate sources
    "use_yellow_boards": True,
    "use_green_boards": True,
    "use_geometric": True,
    "geo_tri_fill": 0.86,       # hull area / min enclosing triangle area
    "geo_circ": 0.86,           # circularity of a round sign
    "geo_min_side": 18,
    "geo_max_center_y": 0.62,
    # stage 2/3 switch (False = keep every candidate, for before/after tests)
    "use_verification": True,
    "contain_thr": 0.65,
}


def color_masks(hsv, p=SIGN_PARAMS):
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red = (((h <= p["red_h_low"]) | (h >= p["red_h_high"]))
           & (s >= p["red_s"]) & (v >= p["red_v"]))
    blue = ((h >= p["blue_h"][0]) & (h <= p["blue_h"][1])
            & (s >= p["blue_s"]) & (v >= p["blue_v"]))
    yellow = ((h >= p["yellow_h"][0]) & (h <= p["yellow_h"][1])
              & (s >= p["yellow_s"]) & (v >= p["yellow_v"]))
    white = (s < 70) & (v > 120)
    return [m.astype(np.uint8) * 255 for m in (red, blue, yellow, white)]


def build_context(image, p=SIGN_PARAMS):
    """Resize to the working width and pre-compute everything the stages need."""
    img_h, img_w = image.shape[:2]
    scale = min(1.0, p["work_width"] / float(img_w))
    work = cv2.resize(image, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA) if scale < 1 else image
    hsv = cv2.cvtColor(cv2.GaussianBlur(work, (3, 3), 0), cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    red, blue, yellow, white = color_masks(hsv, p)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    return {"scale": scale, "work": work, "hsv": hsv, "gray": gray,
            "red": red, "blue": blue, "yellow": yellow, "white": white,
            "edges": edges}


def _box_ok(x, y, w, h, img_h, p, min_side=None, max_cy=None):
    if min(w, h) < (min_side or p["min_side"]) or max(w, h) > p["max_side"]:
        return False
    if not p["min_aspect"] <= w / float(h) <= p["max_aspect"]:
        return False
    return (y + h / 2.0) / img_h <= (max_cy or p["max_center_y"])


def _contained(a, b):
    """Fraction of box a that lies inside box b."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / float(aw * ah)


def _maybe_split_stacked(mask, x, y, w, h):
    """Split two vertically stacked red signs merged by morphological closing.

    A warning triangle mounted right above a prohibitory circle produces a
    tall box (h > 1.38 * w) with a thin horizontal gap in the middle band.
    Chevrons are tall too, so they are skipped via symmetry check.
    """
    if h <= 1.38 * w or h < 36 or w < 16:
        return [(x, y, w, h)]
    roi = mask[y:y + h, x:x + w]
    if refine_red_shape(roi) == "Chevron":
        return [(x, y, w, h)]
    y0, y1 = int(h * 0.25), int(h * 0.75)
    row_density = np.mean(roi[y0:y1, :] > 0, axis=1)
    if row_density.size == 0:
        return [(x, y, w, h)]
    # find the clearest horizontal gap between the top and bottom signs
    min_rel = int(np.argmin(row_density))
    if row_density[min_rel] > 0.20:
        return [(x, y, w, h)]
    split_y = y0 + min_rel
    boxes = []
    for by, bh in ((y, split_y), (y + split_y, h - split_y)):
        sub = mask[by:by + bh, x:x + w]
        ys, xs = np.where(sub > 0)
        if ys.size == 0:
            continue
        nx, ny = x + int(xs.min()), by + int(ys.min())
        nw, nh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        if min(nw, nh) >= 12 and 0.45 <= nw / float(nh) <= 2.2:
            boxes.append((nx, ny, nw, nh))
    return boxes if len(boxes) == 2 else [(x, y, w, h)]


def _color_candidates(ctx, p):
    """Connected red / blue regions with a plausible sign shape."""
    wh = ctx["hsv"].shape[0]
    k3 = np.ones((3, 3), np.uint8)
    out = []
    for color in ("Red", "Blue"):
        mask = ctx[color.lower()]
        iters = 1 if color == "Red" else 2
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3, iterations=iters)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not _box_ok(x, y, w, h, wh, p):
                continue
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            solidity = cv2.contourArea(cnt) / hull_area if hull_area else 0.0
            if color == "Red":
                for bx, by, bw, bh in _maybe_split_stacked(mask, x, y, w, h):
                    roi_red = mask[by:by + bh, bx:bx + bw]
                    base_shape = identify_shape(cnt) if (bx, by, bw, bh) == (x, y, w, h) else "Unknown"
                    if base_shape == "Unknown" and bw <= 1.3 * bh:
                        base_shape = "Chevron"
                    shape = refine_red_shape(roi_red, fallback=base_shape)
                    if shape == "Unknown":
                        if bw > 1.3 * bh:
                            continue
                        shape = "Chevron"
                    out.append({"color": color, "shape": shape, "src": "red",
                                "box": (bx, by, bw, bh), "geom": {"solidity": float(solidity)}})
            else:
                shape = identify_shape(cnt)
                if shape not in ("Circle", "Square", "Triangle", "Octagon"):
                    continue
                out.append({"color": color, "shape": shape, "src": "blue",
                            "box": (x, y, w, h), "geom": {"solidity": float(solidity)}})
    return out


def _board_candidates(ctx, board_mask, p):
    """Signs printed on roadside boards (yellow warning boards, green guide
    boards): round/triangular holes inside a large filled board."""
    wh = ctx["hsv"].shape[0]
    out = []
    m = cv2.morphologyEx(board_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return out
    hier = hier[0]
    for i, cnt in enumerate(contours):
        if hier[i][3] != -1:            # only outer boards
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 40 or bh < 25 or (by + bh / 2.0) / wh > p["max_center_y"]:
            continue
        if cv2.contourArea(cnt) < 0.6 * bw * bh:   # boards are filled rectangles
            continue
        child = hier[i][2]
        while child != -1:
            hole = contours[child]
            x, y, w, h = cv2.boundingRect(hole)
            child = hier[child][0]
            if min(w, h) < 12 or not 0.6 <= w / float(h) <= 1.6:
                continue
            if w * h < 0.03 * bw * bh:
                continue
            shape = identify_shape(hole)
            if shape not in ("Circle", "Triangle", "Octagon", "Square"):
                continue
            out.append({"color": "Red", "shape": shape, "src": "board",
                        "box": (x, y, w, h), "geom": {}})
    return out


def _geometric_candidates(ctx, p):
    """Closed triangle / circle outlines from edges, independent of colour."""
    wh = ctx["work"].shape[0]
    contours, _ = cv2.findContours(ctx["edges"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not _box_ok(x, y, w, h, wh, p, p["geo_min_side"], p["geo_max_center_y"]):
            continue
        if not 0.75 <= w / float(h) <= 1.35:
            continue
        hull = cv2.convexHull(cnt)
        area = cv2.contourArea(hull)
        if area < 0.4 * w * h:
            continue
        # the contour must actually trace the hull (closed outline)
        if cv2.contourArea(cnt) < 0.7 * area:
            continue
        peri = cv2.arcLength(hull, True)
        circ = 4 * np.pi * area / (peri * peri) if peri else 0
        tri_area, _ = cv2.minEnclosingTriangle(hull)
        tri_fill = area / tri_area if tri_area else 0
        approx = cv2.approxPolyDP(hull, 0.04 * peri, True)

        shape = None
        if len(approx) == 3 and tri_fill >= p["geo_tri_fill"]:
            pts = approx.reshape(-1, 2)
            top = pts[:, 1].min()
            # warning signs point up: exactly one vertex near the top
            if np.sum(pts[:, 1] < top + 0.25 * h) == 1:
                shape = "Triangle"
        elif circ >= p["geo_circ"] and len(approx) >= 6:
            shape = "Circle"
        if shape is None:
            continue
        out.append({"color": "Unknown", "shape": shape, "src": "geo",
                    "box": (x, y, w, h),
                    "geom": {"circ": float(circ), "tri": float(tri_fill)}})
    return out


def generate_candidates(ctx, p=SIGN_PARAMS):
    """Stage 1: all region proposals, in working-image coordinates.

    If passed an image array directly, runs the full detect() pipeline for
    backwards compatibility with older callers.
    """
    if isinstance(ctx, np.ndarray):
        return detect(ctx, p)
    cands = _color_candidates(ctx, p)
    if p["use_yellow_boards"]:
        cands += _board_candidates(ctx, ctx["yellow"], p)
    if p["use_green_boards"]:
        h, s, v = ctx["hsv"][:, :, 0], ctx["hsv"][:, :, 1], ctx["hsv"][:, :, 2]
        green = ((h >= 55) & (h <= 95) & (s >= 90) & (v >= 60)).astype(np.uint8) * 255
        cands += _board_candidates(ctx, green, p)
    if p["use_geometric"]:
        cands += _geometric_candidates(ctx, p)
    return cands


def suppress_nested(cands, p=SIGN_PARAMS):
    """Keep strong colour evidence first, then larger boxes; drop boxes that
    are (mostly) inside an already kept box (pictogram parts, duplicates)."""
    cands = sorted(cands, key=lambda c: (c["score"] >= 0.5, c["box"][2] * c["box"][3]),
                   reverse=True)
    kept = []
    for c in cands:
        if any(_contained(c["box"], k["box"]) >= p["contain_thr"]
               or _contained(k["box"], c["box"]) >= p["contain_thr"] for k in kept):
            continue
        kept.append(c)
    return kept


def detect(image, p=SIGN_PARAMS, return_rejected=False):
    """Full pipeline. Returns (detections, colour mask[, rejected candidates]).

    Boxes are returned in original image coordinates."""
    from verification import VERIFY_PARAMS, verify_and_classify

    vp = {**VERIFY_PARAMS, **{k: p[k] for k in VERIFY_PARAMS if k in p}}
    ctx = build_context(image, p)
    cands = generate_candidates(ctx, p)

    accepted, rejected = [], []
    for c in cands:
        if p["use_verification"]:
            ok = verify_and_classify(ctx, c, vp)
        else:
            c.update(score=0.3, sign_type="Unverified", reasons=[])
            ok = True
        (accepted if ok else rejected).append(c)

    kept = suppress_nested(accepted, p)
    s = ctx["scale"]

    def to_orig(c):
        return {"color": c["color"], "shape": c["shape"], "score": c.get("score", 0.0),
                "sign_type": c.get("sign_type"), "src": c["src"],
                "reasons": c.get("reasons", []), "f": c.get("f", {}),
                "box": tuple(int(round(v / s)) for v in c["box"])}

    dets = [to_orig(c) for c in kept]
    mask = ctx["red"] | ctx["blue"]
    if return_rejected:
        return dets, mask, [to_orig(c) for c in rejected]
    return dets, mask


def generate_detections(image, p=SIGN_PARAMS):
    """Backwards compatible wrapper used by detection.py."""
    return detect(image, p)
