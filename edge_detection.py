import cv2
import numpy as np

from preprocessing import (
    apply_gaussian_blur,
    convert_to_grayscale,
    apply_clahe
)


def detect_edges(image, low_threshold=50, high_threshold=150):
    enhanced = apply_clahe(image)
    blurred = apply_gaussian_blur(enhanced)
    gray = convert_to_grayscale(blurred)

    edges = cv2.Canny(
        gray,
        low_threshold,
        high_threshold
    )

    return edges


def connect_edges(edges):
    kernel = np.ones((5, 5), np.uint8)

    connected = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    return connected