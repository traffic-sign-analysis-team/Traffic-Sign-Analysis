import cv2
import math
import numpy as np


def find_contours(mask):
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return contours


def calculate_circularity(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0.0
    return 4.0 * math.pi * area / (perimeter ** 2)


def identify_shape(contour):
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    if perimeter == 0:
        return "Unknown"

    polygon = cv2.approxPolyDP(hull, 0.025 * perimeter, True)
    vertices = len(polygon)
    circularity = calculate_circularity(hull)

    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return "Unknown"

    triangle_area, _ = cv2.minEnclosingTriangle(hull)
    (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
    rect_area = rw * rh
    rect_fill = (hull_area / rect_area) if rect_area > 0 else 0.0

    (_, _), radius = cv2.minEnclosingCircle(hull)
    circle_area = math.pi * (radius ** 2)
    circle_fill = (hull_area / circle_area) if circle_area > 0 else 0.0

    if vertices == 3 or (
        triangle_area > 0 and hull_area / triangle_area >= 0.87
    ):
        return "Triangle"

    # A square/rectangle with slightly rounded corners often produces 5-7
    # polygon vertices and ~0.785 circularity (pi/4), which otherwise gets
    # misclassified as a Circle. Check rectangularity explicitly.
    if vertices == 4 or (rect_fill >= 0.86 and circle_fill < 0.82):
        _, _, w, h = cv2.boundingRect(polygon)
        if h == 0:
            return "Unknown"
        ratio = w / h
        return "Square" if 0.8 <= ratio <= 1.25 else "Rectangle"

    # Distinguish a true Octagon from a Circle: a circle approximated at a
    # finer epsilon (0.015) yields >= 10 vertices, whereas an octagon stays 8.
    fine_vertices = len(cv2.approxPolyDP(hull, 0.015 * perimeter, True))
    if vertices == 8 and fine_vertices == 8 and 0.78 <= circularity <= 0.96:
        return "Octagon"

    if vertices >= 5 and (circularity >= 0.78 or circle_fill >= 0.80):
        return "Circle"

    return "Unknown"


def refine_red_shape(red_roi, fallback="Unknown"):
    """Refine a red sign's shape using raw mask geometry and mirror symmetry.

    Convex-hull polygon approximation frequently confuses rounded Triangles
    and concave Chevrons (> / <) with Circles. On the raw binary red mask:
      * Chevron  : vertically symmetric, horizontally asymmetric (ud - lr >= 0.15)
                   and dense in the centre (inner_red >= 0.30).
      * Triangle : horizontally symmetric, vertically asymmetric (ud - lr <= -0.09)
                   with low enclosing-circle fill and high enclosing-triangle fill.
      * Circle   : symmetric on both axes with high enclosing-circle fill.
    """
    if red_roi is None or red_roi.size == 0:
        return fallback
    h, w = red_roi.shape[:2]
    if h < 6 or w < 6:
        return fallback

    rm = (red_roi > 0).astype(np.float32)
    lr_corr = float(np.mean(rm == rm[:, ::-1]))
    ud_corr = float(np.mean(rm == rm[::-1, :]))
    sym_diff = ud_corr - lr_corr

    inner = rm[h // 4:h - h // 4, w // 4:w - w // 4]
    inner_red = float(inner.mean()) if inner.size else 0.0

    # 1. Chevron (> or < directional guide sign)
    if sym_diff >= 0.15 and lr_corr < 0.65 and inner_red >= 0.30:
        return "Chevron"

    cnts, _ = cv2.findContours(
        (red_roi > 0).astype(np.uint8) * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not cnts:
        return fallback
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return fallback

    tri_area, _ = cv2.minEnclosingTriangle(hull)
    tri_fill = (hull_area / tri_area) if tri_area > 0 else 0.0

    (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
    rect_fill = (hull_area / (rw * rh)) if rw * rh > 0 else 0.0

    (_, _), radius = cv2.minEnclosingCircle(hull)
    circ_fill = (hull_area / (math.pi * radius * radius)) if radius > 0 else 0.0

    # 2. Triangle (upright warning or inverted give-way)
    if (tri_fill >= 0.80 and circ_fill < 0.72) or (
        sym_diff <= -0.09 and tri_fill >= 0.72 and circ_fill < 0.70
    ):
        return "Triangle"

    # 3. Square / Rectangle
    if rect_fill >= 0.86 and circ_fill < 0.82:
        ratio = w / float(h)
        return "Square" if 0.8 <= ratio <= 1.25 else "Rectangle"

    # 4. Circle vs Octagon
    if circ_fill >= 0.76:
        return "Octagon" if fallback == "Octagon" else "Circle"

    return fallback


def is_valid_contour(contour, image_shape):
    height, width = image_shape[:2]
    x, y, w, h = cv2.boundingRect(contour)
    box_area = w * h

    min_side = max(10, int(min(height, width) * 0.012))
    if w <= 0 or h <= 0 or min(w, h) < min_side:
        return False

    if box_area < 120 or box_area > 0.035 * width * height:
        return False

    aspect_ratio = w / h
    if not 0.55 <= aspect_ratio <= 1.8:
        return False

    if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
        return False

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    area = cv2.contourArea(contour)

    if hull_area <= 0 or box_area <= 0:
        return False

    solidity = area / hull_area
    extent = hull_area / box_area

    if solidity < 0.68:
        return False

    if extent < 0.42:
        return False

    return identify_shape(contour) != "Unknown"
