import cv2
import random
import numpy as np
import matplotlib.pyplot as plt

from dataset import download_dataset, load_images
from morphology import get_clean_masks
from segmentation import combine_masks
from edge_detection import detect_edges, connect_edges
from template_matching import load_templates, match_candidate_with_templates
from sign_candidates import generate_candidates, SIGN_PARAMS

from shape_analysis import (
    find_contours,
    identify_shape,
    is_valid_contour
)

PARAMS = {
    # "dataset": colour/shape pipeline tuned on the Kaggle dataset (sign_candidates.py)
    # "legacy" : original mask + template pipeline
    "pipeline": "dataset",
    "templates_dir": "templates",
    "template_threshold": 0.23,
    "red_ring_template_threshold": 0.15,
    "min_box_size": 14,
    "max_box_size": 220,
    "min_aspect_ratio": 0.50,
    "max_aspect_ratio": 2.0,
    "use_edge_candidates": False,
    "use_red_ring_candidates": True,
    "use_triangle_candidates": True,
    "min_edge_area": 550,
    "use_pole_filter": False,
    "min_pole_score": 0.08,
    "min_cylinder_side_score": 0.14,
    "min_cylinder_sides_required": 1,
    "pole_height_factor": 1.6,
    "pole_min_height": 20,
    "pole_width_factor": 0.35,
    "pole_min_half_width": 8,
    "block_white_rectangles": True,
    "white_rect_min_ratio": 0.55,
    "block_green_foliage": True,
    "foliage_green_min_ratio": 0.25,
    "foliage_edge_min_ratio": 0.18,
    "block_flat_wall": True,
    "wall_max_saturation_mean": 42.0,
    "wall_min_low_sat_ratio": 0.72,
    "block_traffic_lights": True,
    "min_internal_edge_ratio": 0.06,
    "iou_threshold": 0.30,
}


def calculate_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    left = max(x1, x2)
    top = max(y1, y2)

    right = min(x1 + w1, x2 + w2)
    bottom = min(y1 + h1, y2 + h2)

    intersection = (
        max(0, right - left) *
        max(0, bottom - top)
    )

    union = w1 * h1 + w2 * h2 - intersection

    if union == 0:
        return 0.0

    return intersection / union


def remove_duplicates(detections, iou_threshold=None):
    if iou_threshold is None:
        iou_threshold = PARAMS["iou_threshold"]

    detections = sorted(
        detections,
        key=lambda d: (
            d["color"] != "Unknown",
            d["box"][2] * d["box"][3]
        ),
        reverse=True
    )

    unique = []

    for detection in detections:
        duplicate = any(
            calculate_iou(
                detection["box"], existing["box"]
            ) >= iou_threshold
            for existing in unique
        )

        if not duplicate:
            unique.append(detection)

    return unique


def is_valid_sign_box(w, h, params=PARAMS):
    min_sz = params["min_box_size"]
    max_sz = params["max_box_size"]

    if w < min_sz or h < min_sz or w > max_sz or h > max_sz:
        return False

    ratio = w / float(h)
    return params["min_aspect_ratio"] <= ratio <= params["max_aspect_ratio"]


def is_excluded_noise(roi, shape, color="Unknown", params=PARAMS):
    if roi is None or roi.size == 0:
        return True

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    edge_ratio = np.mean(mag > 28)

    if edge_ratio < params["min_internal_edge_ratio"]:
        return True

    if params["block_white_rectangles"] and shape == "Rectangle":
        white_mask = (sat < 65) & (val > 180)
        if np.mean(white_mask) >= params["white_rect_min_ratio"]:
            return True

    if params["block_green_foliage"]:
        green_mask = (hue >= 30) & (hue <= 90) & (sat >= 35) & (val >= 30)
        green_ratio = np.mean(green_mask)

        if green_ratio >= params["foliage_green_min_ratio"] and edge_ratio >= 0.12:
            return True

        if green_ratio >= 0.14 and edge_ratio >= params["foliage_edge_min_ratio"]:
            return True

    if params["block_flat_wall"] and color == "Unknown":
        low_sat_ratio = np.mean(sat < 55)
        if (
            float(np.mean(sat)) <= params["wall_max_saturation_mean"]
            and low_sat_ratio >= params["wall_min_low_sat_ratio"]
        ):
            return True

    if params["block_traffic_lights"]:
        bright_core = np.mean(val >= 235)
        very_dark = np.mean(val <= 45)
        if bright_core >= 0.12 and very_dark >= 0.25:
            return True

    return False


def find_red_ring_candidates(image, params=PARAMS):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    red_broad = (
        (((h_ch <= 13) | (h_ch >= 167)) & (s_ch >= 55) & (v_ch >= 45)).astype(np.uint8) * 255
    )
    closed = cv2.morphologyEx(
        red_broad,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8),
        iterations=1
    )

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not is_valid_sign_box(w, h, params=params):
            continue

        roi_s = s_ch[y:y + h, x:x + w]
        roi_v = v_ch[y:y + h, x:x + w]
        roi_red = red_broad[y:y + h, x:x + w] > 0

        if roi_s.size == 0:
            continue

        border = np.ones((h, w), dtype=bool)
        pad_y = max(2, h // 5)
        pad_x = max(2, w // 5)
        if h > 2 * pad_y and w > 2 * pad_x:
            border[pad_y:h - pad_y, pad_x:w - pad_x] = False

        inner = ~border
        border_red_ratio = np.mean(roi_red[border]) if np.any(border) else 0.0
        inner_white_ratio = (
            np.mean((roi_s[inner] < 95) & (roi_v[inner] > 110))
            if np.any(inner) else 0.0
        )
        inner_dark_digit_ratio = (
            np.mean(roi_v[inner] < 95)
            if np.any(inner) else 0.0
        )

        if (
            border_red_ratio >= 0.16
            and inner_white_ratio >= 0.22
            and inner_dark_digit_ratio >= 0.03
        ):
            candidates.append(("Red", "Circle", (x, y, w, h), True))

    return candidates


def find_triangle_sign_candidates(image, params=PARAMS):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    yellow_sign = (
        (h_ch >= 16) & (h_ch <= 34) & (s_ch >= 55) & (v_ch >= 75)
    ).astype(np.uint8) * 255

    closed = cv2.morphologyEx(
        yellow_sign,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), np.uint8),
        iterations=1
    )

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not is_valid_sign_box(w, h, params=params):
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area < 320:
            continue

        tri_area, _ = cv2.minEnclosingTriangle(hull)
        tri_ratio = (hull_area / tri_area) if tri_area > 0 else 0.0
        if tri_ratio < 0.74:
            continue

        roi_v = v_ch[y:y + h, x:x + w]
        roi_y = yellow_sign[y:y + h, x:x + w] > 0
        if roi_v.size == 0:
            continue

        yellow_ratio = np.mean(roi_y)
        dark_ratio = np.mean(roi_v < 85)

        if yellow_ratio >= 0.38 and dark_ratio >= 0.05:
            candidates.append(("Yellow", "Triangle", (x, y, w, h), False))

    return candidates


def _score_cylinder_region(region_bgr, orientation="vertical"):
    if region_bgr.size == 0 or region_bgr.shape[0] < 8 or region_bgr.shape[1] < 8:
        return 0.0

    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    gray_pipe = (sat < 85) & (val > 45) & (val < 225)
    dark_pipe = val < 105
    bright_metal = (sat < 65) & (val >= 180)
    material_ratio = np.mean(gray_pipe | dark_pipe | bright_metal)

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    abs_x = np.abs(sobel_x)
    abs_y = np.abs(sobel_y)

    if orientation == "vertical":
        aligned_edges = np.mean((abs_x > 30) & (abs_x > abs_y * 1.35))
        c_start = max(0, gray.shape[1] // 2 - max(2, gray.shape[1] // 6))
        c_end = min(gray.shape[1], gray.shape[1] // 2 + max(3, gray.shape[1] // 6))
        core_profile = np.mean(abs_x[:, c_start:c_end] > 25)
    else:
        aligned_edges = np.mean((abs_y > 30) & (abs_y > abs_x * 1.35))
        r_start = max(0, gray.shape[0] // 2 - max(2, gray.shape[0] // 6))
        r_end = min(gray.shape[0], gray.shape[0] // 2 + max(3, gray.shape[0] // 6))
        core_profile = np.mean(abs_y[r_start:r_end, :] > 25)

    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    shading_gradient = np.mean((laplacian > 15) & (laplacian < 90))

    return float(
        0.30 * material_ratio +
        0.35 * aligned_edges +
        0.20 * core_profile +
        0.15 * shading_gradient
    )


def has_surrounding_cylinder(image, x, y, w, h, params=PARAMS):
    img_h, img_w = image.shape[:2]
    center_x = x + w // 2
    center_y = y + h // 2

    half_v = max(params["pole_min_half_width"], int(w * params["pole_width_factor"]))
    v_left = max(0, center_x - half_v)
    v_right = min(img_w, center_x + half_v)

    half_h = max(6, int(h * 0.30))
    h_top = max(0, center_y - half_h)
    h_bottom = min(img_h, center_y + half_h)

    bottom_region = image[
        min(img_h, y + h):min(img_h, y + h + max(params["pole_min_height"], int(h * params["pole_height_factor"]))),
        v_left:v_right
    ]
    top_region = image[
        max(0, y - max(16, int(h * 0.9))):max(0, y),
        v_left:v_right
    ]
    left_region = image[
        h_top:h_bottom,
        max(0, x - max(16, int(w * 0.85))):max(0, x)
    ]
    right_region = image[
        h_top:h_bottom,
        min(img_w, x + w):min(img_w, x + w + max(16, int(w * 0.85)))
    ]

    scores = {
        "bottom": _score_cylinder_region(bottom_region, "vertical"),
        "top": _score_cylinder_region(top_region, "vertical"),
        "left": _score_cylinder_region(left_region, "horizontal"),
        "right": _score_cylinder_region(right_region, "horizontal"),
    }

    bottom_ok = scores["bottom"] >= params["min_pole_score"]
    matched_sides = [
        side for side, val in scores.items()
        if val >= params["min_cylinder_side_score"]
    ]

    is_valid = bottom_ok or (len(matched_sides) >= params["min_cylinder_sides_required"])
    return is_valid, scores, matched_sides


def has_support_pole(image, x, y, w, h, min_pole_score=None, params=PARAMS):
    if min_pole_score is not None:
        local_params = dict(params)
        local_params["min_pole_score"] = min_pole_score
        is_valid, _, _ = has_surrounding_cylinder(image, x, y, w, h, params=local_params)
        return is_valid

    is_valid, _, _ = has_surrounding_cylinder(image, x, y, w, h, params=params)
    return is_valid


def detect_signs(image, use_edge_candidates=None, templates=None, params=PARAMS):
    if use_edge_candidates is None:
        use_edge_candidates = params["use_edge_candidates"]

    if params.get("pipeline", "legacy") == "dataset":
        detections, mask = generate_candidates(image, SIGN_PARAMS)
        edges = detect_edges(image)
        return detections, mask, edges

    if templates is None:
        templates = load_templates(params["templates_dir"])

    red, blue, yellow = get_clean_masks(image)

    combined_mask = combine_masks(red, blue, yellow)

    edges = detect_edges(image)
    connected_edges = connect_edges(edges)

    sources = [
        ("Red", red),
        ("Blue", blue),
        ("Yellow", yellow)
    ]

    if use_edge_candidates:
        sources.append(("Unknown", connected_edges))

    raw_candidates = []

    for color, mask in sources:
        contours = find_contours(mask)

        for contour in contours:
            if not is_valid_contour(contour, image.shape):
                continue

            if color == "Unknown":
                if cv2.contourArea(contour) < params["min_edge_area"]:
                    continue

            shape = identify_shape(contour)
            if shape == "Unknown":
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if not is_valid_sign_box(w, h, params=params):
                continue

            raw_candidates.append((color, shape, (x, y, w, h), False))

    if params["use_red_ring_candidates"]:
        raw_candidates.extend(find_red_ring_candidates(image, params=params))

    if params["use_triangle_candidates"]:
        raw_candidates.extend(find_triangle_sign_candidates(image, params=params))

    if not raw_candidates:
        print("No raw candidates passed contour/shape filters.")

    detections = []

    for color, shape, (x, y, w, h), is_ring_candidate in raw_candidates:
        if color == "Unknown":
            continue

        roi = image[y:y + h, x:x + w]

        if is_excluded_noise(roi, shape, color=color, params=params):
            print(f"Excluded noise {color} {shape} {x, y, w, h}")
            continue

        active_threshold = (
            params["red_ring_template_threshold"]
            if is_ring_candidate else params["template_threshold"]
        )

        is_match, score, best_name = match_candidate_with_templates(
            roi, templates, threshold=active_threshold
        )

        if params["use_pole_filter"]:
            has_pole, cyl_scores, cyl_sides = (
                has_surrounding_cylinder(image, x, y, w, h, params=params)
                if is_match else (False, {}, [])
            )
            passed = is_match and has_pole
        else:
            has_pole = None
            cyl_scores = {}
            cyl_sides = []
            passed = is_match

        print(
            f"Candidate {color} {shape} {x, y, w, h} -> "
            f"score={score:.3f}, template={best_name}, "
            f"match={is_match}, pole={has_pole}, "
            f"sides={cyl_sides}, cyl={ {k: round(v, 3) for k, v in cyl_scores.items()} }"
        )

        if not passed:
            continue

        box = (x, y, w, h)

        detections.append({
            "color": color,
            "shape": shape,
            "box": box
        })

    detections = remove_duplicates(detections, iou_threshold=params["iou_threshold"])

    return detections, combined_mask, edges


def draw_detections(image, detections):
    result = image.copy()

    for detection in detections:
        x, y, w, h = detection["box"]

        color = detection["color"]
        shape = detection["shape"]

        label = f"{color} {shape}"

        cv2.rectangle(
            result,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            label,
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    return result


def _render_panels(fig, axes, image_path, templates=None, params=PARAMS):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Image could not be loaded: {image_path}")
        return

    print("-" * 60)
    print("Selected image:", image_path.name)
    detections, mask, edges = detect_signs(image, templates=templates, params=params)
    result = draw_detections(image, detections)
    print("Detected candidates:", len(detections))

    ax1, ax2, ax3, ax4 = axes
    for ax in axes:
        ax.clear()

    ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax1.set_title(f"Original Image ({image_path.name})")
    ax1.axis("off")

    ax2.imshow(mask, cmap="gray", vmin=0, vmax=255)
    ax2.set_title("Cleaned Color Mask")
    ax2.axis("off")

    ax3.imshow(edges, cmap="gray", vmin=0, vmax=255)
    ax3.set_title("Canny Edge Detection")
    ax3.axis("off")

    ax4.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    ax4.set_title(f"Traffic Sign Candidates [Space: Next | Found: {len(detections)}]")
    ax4.axis("off")

    fig.canvas.draw_idle()


def show_detection(image, templates=None, params=PARAMS, images=None, image_path=None):
    fig, axes_grid = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes_grid.ravel()
    fig.canvas.manager.set_window_title("Traffic Sign Detection - Press SPACE for next")

    pool = images if images else []
    state = {"busy": False}

    def pick_next_path():
        if pool:
            return random.choice(pool)
        return image_path

    def on_key(event):
        if state["busy"]:
            return
        if event.key == " ":
            state["busy"] = True
            try:
                next_path = pick_next_path()
                if next_path is not None:
                    _render_panels(fig, axes, next_path, templates=templates, params=params)
            finally:
                state["busy"] = False
        elif event.key in ("q", "escape"):
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)

    if image_path is not None:
        _render_panels(fig, axes, image_path, templates=templates, params=params)
    else:
        detections, mask, edges = detect_signs(image, templates=templates, params=params)
        result = draw_detections(image, detections)
        print("Detected candidates:", len(detections))

        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title("Cleaned Color Mask")
        axes[1].axis("off")

        axes[2].imshow(edges, cmap="gray", vmin=0, vmax=255)
        axes[2].set_title("Canny Edge Detection")
        axes[2].axis("off")

        axes[3].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        axes[3].set_title(f"Traffic Sign Candidates [Space: Next | Found: {len(detections)}]")
        axes[3].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    dataset_path = download_dataset()
    images = load_images(dataset_path)
    templates = load_templates(PARAMS["templates_dir"])

    if images:
        first_path = random.choice(images)
        first_image = cv2.imread(str(first_path))

        if first_image is not None:
            show_detection(
                first_image,
                templates=templates,
                params=PARAMS,
                images=images,
                image_path=first_path
            )
        else:
            print("Image could not be loaded.")
    else:
        print("No images found.")