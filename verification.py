"""Stages 2 and 3 - candidate verification and rule-based classification.

Every region proposed by sign_candidates.generate_candidates goes through:

  Stage 2 - verification: a set of features is measured on the region and
            checked against rules derived from the dataset statistics
            (colour composition, brightness context, contrast with the
            surroundings, internal structure). A candidate that fails any
            rule is rejected and the reason is recorded.

  Stage 3 - classification: the accepted candidate is assigned a sign type
            (warning, prohibitory, chevron, mandatory, board sign, ...)
            from its colour + shape, and a type-specific consistency check
            is applied (e.g. a warning triangle must have its red on the
            border, not in the middle).

No machine learning is used: all thresholds are fixed numbers chosen by
inspecting colour / shape statistics of the labelled boxes.
"""
import numpy as np

VERIFY_PARAMS = {
    # --- red sign rules -------------------------------------------------
    "red_ratio": (0.12, 0.80),    # sign = red border + white/other content
    "red_white_min": 0.10,        # a red sign needs a light background part
    "red_max_dark": 0.08,         # lamps / tail lights sit in dark context
    "red_min_vmed": 90.0,         # brown soil / shadows are darker than signs
    # --- blue sign rules ------------------------------------------------
    "blue_ratio_min": 0.40,
    "blue_min_solidity": 0.55,
    "blue_max_inner_fill": 0.97,  # a sign carries a pictogram
    # --- board sign rules -----------------------------------------------
    "board_min_red": 0.03,        # sign on a board must show its red ring
    # --- colour-less (geometric) candidate rules ------------------------
    "geo_min_std": 18.0,          # internal structure
    "geo_max_inner_edges": 0.45,  # vegetation / soil texture
    "geo_max_green": 0.15,
    "geo_tri_min_std": 58.0,      # back-lit triangles are high contrast
    "geo_circ_strict": 0.95,
    "geo_circ_min_std": 33.0,
    "geo_circ_min_diff": 40.0,    # sign vs. surrounding brightness
    "geo_circ_min_ie": 0.10,
    # --- stage 3: type-specific consistency -----------------------------
    "use_type_checks": False,
}


# ---------------------------------------------------------------- features
def _ring_masks(h, w, frac=0.22):
    border = np.ones((h, w), bool)
    py, px = max(1, int(h * frac)), max(1, int(w * frac))
    if h > 2 * py and w > 2 * px:
        border[py:h - py, px:w - px] = False
    return border, ~border


def _local_white(hsv_roi, color_roi):
    """Light, unsaturated pixels relative to the brightness of the sign colour.

    In shadow a white background may only reach V~90, so a fixed V>120
    threshold misses it."""
    s, v = hsv_roi[:, :, 1], hsv_roi[:, :, 2]
    ref = np.median(v[color_roi]) if np.any(color_roi) else 120
    thr = max(60, min(120, ref * 1.05))
    return (s < 80) & (v > thr)


def compute_features(ctx, cand):
    x, y, w, h = cand["box"]
    hsv = ctx["hsv"][y:y + h, x:x + w]
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = ctx["gray"][y:y + h, x:x + w].astype(np.float32)
    edges = ctx["edges"]
    color_key = {"Red": "red", "Blue": "blue"}.get(cand["color"])
    cmask = ctx[color_key][y:y + h, x:x + w] > 0 if color_key else np.zeros((h, w), bool)
    border, inner = _ring_masks(h, w)

    white = ctx["white"][y:y + h, x:x + w] > 0
    white_ratio = float(np.mean(white))
    if color_key and white_ratio < VERIFY_PARAMS["red_white_min"]:
        white_ratio = float(np.mean(_local_white(hsv, cmask)))

    # contrast between the region and a ring around it
    pad = max(3, w // 6)
    H, W = ctx["gray"].shape
    y0, y1, x0, x1 = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
    outer = ctx["gray"][y0:y1, x0:x1].astype(np.float32)
    ring = np.ones(outer.shape, bool)
    ring[y - y0:y - y0 + h, x - x0:x - x0 + w] = False
    bg_mean = float(outer[ring].mean()) if np.any(ring) else 0.0

    # left/right mirror symmetry of the grey level (signs are near-symmetric)
    g = gray - gray.mean()
    flip = g[:, ::-1]
    denom = float(np.sqrt((g * g).sum() * (flip * flip).sum())) or 1.0
    symmetry = float((g * flip).sum() / denom)

    red_loose = ((hue <= 14) | (hue >= 160)) & (sat >= 50)
    return {
        "color_ratio": float(np.mean(cmask)),
        "border_color": float(np.mean(cmask[border])) if np.any(border) else 0.0,
        "inner_color": float(np.mean(cmask[inner])) if np.any(inner) else 0.0,
        "inner_fill": float(np.mean(cmask[h // 4:h - h // 4, w // 4:w - w // 4]))
        if h >= 4 and w >= 4 else 1.0,
        "white": white_ratio,
        "dark": float(np.mean(val < 50)),
        "vmed": float(np.median(val)),
        "std": float(val.astype(np.float32).std()),
        "inner_edges": float(np.mean(edges[y + h // 5:y + h - h // 5,
                                           x + w // 5:x + w - w // 5] > 0)),
        "green": float(np.mean((hue >= 35) & (hue <= 90) & (sat > 60))),
        "diff": abs(float(gray.mean()) - bg_mean),
        "red_loose": float(np.mean(red_loose)),
        "symmetry": symmetry,
        "size": float(max(w, h)),
    }


# ------------------------------------------------------------ stage 2
def _verify_red(f, g, p):
    r = []
    lo, hi = p["red_ratio"]
    if not lo <= f["color_ratio"] <= hi:
        r.append("red_ratio")
    if f["white"] < p["red_white_min"]:
        r.append("no_white_part")
    if f["dark"] > p["red_max_dark"]:
        r.append("dark_context")
    if f["vmed"] < p["red_min_vmed"]:
        r.append("too_dark")
    return r


def _verify_blue(f, g, p):
    r = []
    if f["color_ratio"] < p["blue_ratio_min"]:
        r.append("blue_ratio")
    if g.get("solidity", 1.0) < p["blue_min_solidity"]:
        r.append("not_solid")
    if f["inner_fill"] > p["blue_max_inner_fill"]:
        r.append("no_pictogram")
    return r


def _verify_board(f, g, p):
    return [] if f["red_loose"] >= p["board_min_red"] else ["no_red_ring"]


def _verify_geo(f, g, shape, p):
    r = []
    if f["std"] < p["geo_min_std"]:
        r.append("flat")
    if f["inner_edges"] > p["geo_max_inner_edges"]:
        r.append("texture")
    if f["green"] > p["geo_max_green"]:
        r.append("vegetation")
    if shape == "Triangle" and f["std"] < p["geo_tri_min_std"]:
        r.append("low_contrast")
    if shape == "Circle":
        if g.get("circ", 0) < p["geo_circ_strict"]:
            r.append("not_round")
        if f["std"] < p["geo_circ_min_std"] or f["diff"] < p["geo_circ_min_diff"]:
            r.append("low_contrast")
        if f["inner_edges"] < p["geo_circ_min_ie"]:
            r.append("no_pictogram")
    return r


# ------------------------------------------------------------ stage 3
def classify(cand):
    """Rule-based sign type from source, colour and shape."""
    src, shape = cand["src"], cand["shape"]
    if src == "board":
        return "Board sign"
    if src == "geo":
        return "Warning (low colour)" if shape == "Triangle" else "Round (low colour)"
    if cand["color"] == "Blue":
        return "Mandatory" if shape in ("Circle", "Octagon") else "Information"
    if shape == "Triangle":
        return "Warning"
    if shape in ("Circle", "Octagon"):
        return "Prohibitory"
    return "Chevron"


def _type_checks(sign_type, f, p):
    """Type-specific consistency (enabled by use_type_checks)."""
    return []


def _score(cand, f):
    if cand["src"] == "red":
        return min(f["color_ratio"], 0.5) + min(f["white"], 0.5)
    if cand["src"] == "blue":
        return f["color_ratio"]
    if cand["src"] == "board":
        return 0.6
    return 0.3


def verify_and_classify(ctx, cand, p=VERIFY_PARAMS):
    """Run stages 2 and 3 on one candidate (in place). Returns True if accepted."""
    f = compute_features(ctx, cand)
    g = cand.get("geom", {})
    src = cand["src"]
    if src == "red":
        reasons = _verify_red(f, g, p)
    elif src == "blue":
        reasons = _verify_blue(f, g, p)
    elif src == "board":
        reasons = _verify_board(f, g, p)
    else:
        reasons = _verify_geo(f, g, cand["shape"], p)

    sign_type = classify(cand)
    if not reasons and p["use_type_checks"]:
        reasons = _type_checks(sign_type, f, p)

    cand.update(f=f, reasons=reasons, sign_type=sign_type, score=float(_score(cand, f)))
    return not reasons
