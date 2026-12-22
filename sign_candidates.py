"""Dataset-tuned candidate generation / verification.

Tuned on barzansaeedpour/traffic-sign-detection (Iranian road signs, dashcam
frames). Statistics measured on the labelled boxes:
  * images are 1280x720 or 3856x2764 -> everything is processed at a fixed
    working width so pixel thresholds mean the same thing on both.
  * red with S>=80 & V>=70 is ~400x more frequent inside signs than in the
    background (brown soil / dashboard are rejected); blue only separates
    from the sky with S>=150.
  * free-standing yellow blobs were never signs (sand, barriers, tunnel
    lamps) but yellow roadside boards carry signs -> look *inside* them.
  * back-lit signs lose their colour -> extra strict geometric source.
  * sign centres lie in the 25%-60% vertical band; the bottom of the frame
    is the car dashboard.
"""
import cv2
import numpy as np

from shape_analysis import identify_shape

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
    # verification
    "red_ratio": (0.12, 0.80),
    "red_white_min": 0.10,
    "blue_ratio_min": 0.40,
    "min_solidity": 0.55,
    "contain_thr": 0.65,
    # extra candidate sources
    "use_yellow_boards": True,
    "use_green_boards": True,
    "use_geometric": True,
    "geo_tri_fill": 0.86,       # hull area / min enclosing triangle area
    "geo_circ": 0.86,           # circularity of a round sign
    "geo_min_side": 18,
    "geo_max_center_y": 0.62,
    "geo_tri_min_std": 58.0,     # back-lit triangles are high contrast
    "geo_circ_strict": 0.95,
    "geo_circ_min_std": 33.0,
    "geo_circ_min_diff": 40.0,   # sign vs. surrounding brightness
    "geo_circ_min_ie": 0.10,
    "board_min_red": 0.03,       # sign on a board must show its red ring
    "red_max_dark": 0.08,        # lamps / tail lights sit in dark context
    "red_min_vmed": 90.0,         # brown soil / shadows are darker than signs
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


def _local_white(hsv_roi, color_roi):
    """Light, unsaturated pixels relative to the brightness of the sign colour.

    In shadow a white background may only reach V~90, so a fixed V>120
    threshold misses it."""
    s, v = hsv_roi[:, :, 1], hsv_roi[:, :, 2]
    ref = np.median(v[color_roi]) if np.any(color_roi) else 120
    thr = max(60, min(120, ref * 1.05))
    return (s < 80) & (v > thr)


def _red_blue_candidates(hsv, red, blue, white, p):
    wh = hsv.shape[0]
    k3 = np.ones((3, 3), np.uint8)
    out = []
    for color, mask in (("Red", red), ("Blue", blue)):
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3, iterations=2)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not _box_ok(x, y, w, h, wh, p):
                continue
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            roi = (slice(y, y + h), slice(x, x + w))
            cmask = mask[roi] > 0
            ratio = np.mean(cmask)
            shape = identify_shape(cnt)

            if color == "Red":
                lo, hi = p["red_ratio"]
                if not lo <= ratio <= hi:
                    continue
                white_ratio = np.mean(white[roi] > 0)
                if white_ratio < p["red_white_min"]:
                    white_ratio = np.mean(_local_white(hsv[roi], cmask))
                    if white_ratio < p["red_white_min"]:
                        continue
                if shape == "Unknown":
                    if w > 1.3 * h:
                        continue
                    shape = "Chevron"
                score = min(ratio, 0.5) + min(white_ratio, 0.5)
                feats = {"dark": float(np.mean(hsv[roi][:, :, 2] < 50)),
                         "vmed": float(np.median(hsv[roi][:, :, 2]))}
                if feats["dark"] > p["red_max_dark"] or feats["vmed"] < p["red_min_vmed"]:
                    continue
            else:
                solidity = cv2.contourArea(cnt) / hull_area if hull_area else 0
                if ratio < p["blue_ratio_min"] or solidity < p["min_solidity"]:
                    continue
                if shape not in ("Circle", "Square", "Triangle", "Octagon"):
                    continue
                inner = cmask[h // 4:h - h // 4, w // 4:w - w // 4]
                if inner.size and np.mean(inner) > 0.97:   # no pictogram
                    continue
                score = ratio
                feats = {}
            out.append({"color": color, "shape": shape, "score": float(score),
                        "box": (x, y, w, h), "src": color.lower(), "f": feats})
    return out


def _board_candidates(hsv, board_mask, p, min_red):
    """Signs printed on roadside boards (yellow warning boards, green guide
    boards): round/triangular non-board holes inside a large filled board."""
    wh = hsv.shape[0]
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
            hr = hsv[y:y + h, x:x + w]
            hh, hs = hr[:, :, 0], hr[:, :, 1]
            red_loose = float(np.mean(((hh <= 14) | (hh >= 160)) & (hs >= 50)))
            if red_loose < min_red:
                continue
            out.append({"color": "Red", "shape": shape, "score": 0.6,
                        "box": (x, y, w, h), "src": "board", "f": {"red": red_loose}})
    return out


def _geometric_candidates(work, hsv, p):
    """Strict triangles / circles from edges, independent of colour.

    Catches back-lit signs (dark silhouettes against the sky) and white
    round signs."""
    wh = work.shape[0]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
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
        tri_area, tri = cv2.minEnclosingTriangle(hull)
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

        roi_v = hsv[y:y + h, x:x + w, 2].astype(np.float32)
        roi_g = gray[y:y + h, x:x + w]
        # a sign has internal structure (pictogram / border)
        if roi_v.std() < 18:
            continue
        # vegetation / soil textures are dense in edges, signs are not
        inner_edges = np.mean(edges[y + h // 5:y + h - h // 5, x + w // 5:x + w - w // 5] > 0)
        if inner_edges > 0.45:
            continue
        sat = hsv[y:y + h, x:x + w, 1]
        hue = hsv[y:y + h, x:x + w, 0]
        green = np.mean((hue >= 35) & (hue <= 90) & (sat > 60))
        if green > 0.15:
            continue
        # contrast between the outline ring and its immediate surroundings
        pad = max(3, w // 6)
        y0, y1 = max(0, y - pad), min(wh, y + h + pad)
        x0, x1 = max(0, x - pad), min(work.shape[1], x + w + pad)
        outer = gray[y0:y1, x0:x1].astype(np.float32)
        ring = np.ones(outer.shape, bool)
        ring[y - y0:y - y0 + h, x - x0:x - x0 + w] = False
        bg_std = float(outer[ring].std()) if np.any(ring) else 99.0
        bg_mean = float(outer[ring].mean()) if np.any(ring) else 0.0
        diff = abs(float(roi_g.mean()) - bg_mean)
        std = float(roi_v.std())
        if shape == "Triangle" and std < p["geo_tri_min_std"]:
            continue
        if shape == "Circle" and (circ < p["geo_circ_strict"] or std < p["geo_circ_min_std"]
                                  or diff < p["geo_circ_min_diff"]
                                  or inner_edges < p["geo_circ_min_ie"]):
            continue
        out.append({"color": "Unknown", "shape": shape, "score": 0.3,
                    "box": (x, y, w, h), "src": "geo",
                    "f": {"circ": float(circ), "tri": float(tri_fill), "std": float(roi_v.std()),
                          "ie": float(inner_edges), "bgstd": bg_std,
                          "diff": abs(float(roi_g.mean()) - bg_mean),
                          "bgsat": float(np.mean(hsv[y0:y1, x0:x1, 1]))}})
    return out


def generate_candidates(image, p=SIGN_PARAMS):
    """Return (detections, colour mask) in original image coordinates."""
    img_h, img_w = image.shape[:2]
    scale = min(1.0, p["work_width"] / float(img_w))
    work = cv2.resize(image, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA) if scale < 1 else image
    hsv = cv2.cvtColor(cv2.GaussianBlur(work, (3, 3), 0), cv2.COLOR_BGR2HSV)
    red, blue, yellow, white = color_masks(hsv, p)

    cands = _red_blue_candidates(hsv, red, blue, white, p)
    if p["use_yellow_boards"]:
        cands += _board_candidates(hsv, yellow, p, p["board_min_red"])
    if p["use_green_boards"]:
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        green = ((h >= 55) & (h <= 95) & (s >= 90) & (v >= 60)).astype(np.uint8) * 255
        cands += _board_candidates(hsv, green, p, p["board_min_red"])
    if p["use_geometric"]:
        cands += _geometric_candidates(work, hsv, p)

    # colour evidence first, then larger boxes; drop boxes inside kept ones
    cands.sort(key=lambda c: (c["score"] >= 0.5, c["box"][2] * c["box"][3]), reverse=True)
    kept = []
    for c in cands:
        if any(_contained(c["box"], k["box"]) >= p["contain_thr"]
               or _contained(k["box"], c["box"]) >= p["contain_thr"] for k in kept):
            continue
        kept.append(c)

    dets = []
    for c in kept:
        dets.append({"color": c["color"], "shape": c["shape"], "score": c["score"],
                     "src": c.get("src"), "f": c.get("f", {}),
                     "box": tuple(int(round(v / scale)) for v in c["box"])})
    return dets, (red | blue)
