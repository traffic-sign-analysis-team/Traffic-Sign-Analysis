import cv2
import numpy as np

from preprocessing import apply_clahe
from segmentation import (
    convert_to_hsv, create_red_mask, create_blue_mask, create_yellow_mask
)


def apply_erosion(mask, kernel_size=3):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.erode(mask, kernel, iterations=1)


def apply_dilation(mask, kernel_size=3):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


def apply_opening(mask, kernel_size=3):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)


def apply_closing(mask, kernel_size=3):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)


def clean_mask(mask):
    opened = apply_opening(mask, kernel_size=3)
    return apply_closing(opened, kernel_size=5)


def get_clean_masks(image):
    enhanced = apply_clahe(image)
    hsv = convert_to_hsv(enhanced)
    return tuple(clean_mask(mask) for mask in (
        create_red_mask(hsv), create_blue_mask(hsv), create_yellow_mask(hsv)
    ))