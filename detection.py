import cv2
import random
import numpy as np
import matplotlib.pyplot as plt

from dataset import download_dataset, load_images
from morphology import get_clean_masks
from segmentation import combine_masks
from edge_detection import detect_edges, connect_edges
from template_matching import load_templates, match_candidate_with_templates

from shape_analysis import (
    find_contours,
    identify_shape,
    is_valid_contour
)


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


def remove_duplicates(detections, iou_threshold=0.3):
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


def is_valid_sign_box(w, h):
    if w < 18 or h < 18 or w > 220 or h > 220:
        return False
    ratio = w / float(h)
    return 0.4 <= ratio <= 2.5


def has_support_pole(image, x, y, w, h, min_pole_score=0.08):
    img_h, img_w = image.shape[:2]

    pole_top = y + h
    pole_bottom = min(img_h, y + h + max(20, int(h * 1.6)))
    if pole_bottom - pole_top < 12:
        return False

    center_x = x + w // 2
    strip_half_w = max(8, int(w * 0.35))
    pole_left = max(0, center_x - strip_half_w)
    pole_right = min(img_w, center_x + strip_half_w)

    if pole_right - pole_left < 8:
        return False

    strip_bgr = image[pole_top:pole_bottom, pole_left:pole_right]
    strip_gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    strip_hsv = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2HSV)

    # Gri / metalik / koyu direk tonlari: dusuk doygunluk (S < 95) veya koyu govde (V < 140)
    sat = strip_hsv[:, :, 1]
    val = strip_hsv[:, :, 2]
    gray_or_dark_mask = ((sat < 95) & (val > 35)) | (val < 120)
    color_ratio = np.mean(gray_or_dark_mask)

    # Dikey kenar yogunlugu (diregin iki yan kenari)
    sobel_x = cv2.Sobel(strip_gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(strip_gray, cv2.CV_32F, 0, 1, ksize=3)
    abs_x = np.abs(sobel_x)
    abs_y = np.abs(sobel_y)

    vertical_edge_ratio = np.mean((abs_x > 25) & (abs_x > abs_y * 1.2))

    # Orta sutunda surekli dikey hat kontrolu
    mid_start = max(0, strip_gray.shape[1] // 2 - max(2, strip_gray.shape[1] // 6))
    mid_end = min(strip_gray.shape[1], strip_gray.shape[1] // 2 + max(3, strip_gray.shape[1] // 6))
    center_col_edge = np.mean(abs_x[:, mid_start:mid_end] > 20)

    pole_score = (
        0.45 * color_ratio +
        0.35 * vertical_edge_ratio +
        0.20 * center_col_edge
    )

    return pole_score >= min_pole_score


def detect_signs(image, use_edge_candidates=True, templates=None):
    if templates is None:
        templates = load_templates("templates")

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

    detections = []

    for color, mask in sources:
        contours = find_contours(mask)

        for contour in contours:
            if not is_valid_contour(contour, image.shape):
                continue

            if color == "Unknown":
                if cv2.contourArea(contour) < 400:
                    continue

            shape = identify_shape(contour)
            if shape == "Unknown":
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if not is_valid_sign_box(w, h):
                continue

            roi = image[y:y + h, x:x + w]

            is_match, score, best_name = match_candidate_with_templates(
                roi, templates, threshold=0.30
            )
            has_pole = has_support_pole(image, x, y, w, h) if is_match else False

            print(
                f"Candidate {color} {shape} {x, y, w, h} -> "
                f"score={score:.3f}, template={best_name}, "
                f"match={is_match}, pole={has_pole}"
            )

            if not (is_match and has_pole):
                continue

            box = (x, y, w, h)

            detections.append({
                "color": color,
                "shape": shape,
                "box": box
            })

    detections = remove_duplicates(detections)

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


def show_detection(image, templates=None):
    detections, mask, edges = detect_signs(image, templates=templates)

    result = draw_detections(image, detections)

    print("Detected candidates:", len(detections))

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(mask, cmap="gray", vmin=0, vmax=255)
    plt.title("Cleaned Color Mask")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(edges, cmap="gray", vmin=0, vmax=255)
    plt.title("Canny Edge Detection")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title("Traffic Sign Candidates")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    dataset_path = download_dataset()
    images = load_images(dataset_path)
    templates = load_templates("templates")

    if images:
        image_path = random.choice(images)
        image = cv2.imread(str(image_path))

        if image is not None:
            print("Selected image:", image_path.name)
            show_detection(image, templates=templates)
        else:
            print("Image could not be loaded.")
    else:
        print("No images found.")