import cv2
import math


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
    triangle_area, _ = cv2.minEnclosingTriangle(hull)

    if vertices == 3 or (
        triangle_area > 0 and hull_area / triangle_area >= 0.87
    ):
        return "Triangle"

    if vertices == 4:
        _, _, w, h = cv2.boundingRect(polygon)
        if h == 0:
            return "Unknown"
        ratio = w / h
        return "Square" if 0.8 <= ratio <= 1.25 else "Rectangle"

    if vertices == 8 and circularity >= 0.75:
        return "Octagon"

    if vertices >= 5 and circularity >= 0.72:
        return "Circle"

    return "Unknown"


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