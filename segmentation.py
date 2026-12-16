import cv2
import numpy as np


def convert_to_hsv(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def _create_hsv_mask(hsv_image, lower_bounds, upper_bounds, min_sat=75, min_val=55, max_val=240):
    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    for lower, upper in zip(lower_bounds, upper_bounds):
        low = np.array([
            lower[0],
            max(lower[1], min_sat),
            max(lower[2], min_val)
        ], dtype=np.uint8)
        high = np.array([
            upper[0],
            upper[1],
            min(upper[2], max_val)
        ], dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv_image, low, high))
    return mask


def get_red_mask(image):
    hsv = convert_to_hsv(image)
    lower = [(0, 75, 55), (170, 75, 55)]
    upper = [(10, 255, 240), (180, 255, 240)]
    return _create_hsv_mask(hsv, lower, upper, min_sat=80, min_val=55, max_val=240)


def get_blue_mask(image):
    hsv = convert_to_hsv(image)
    lower = [(95, 75, 55)]
    upper = [(135, 255, 240)]
    return _create_hsv_mask(hsv, lower, upper, min_sat=80, min_val=55, max_val=240)


def get_yellow_mask(image):
    hsv = convert_to_hsv(image)
    lower = [(18, 85, 70)]
    upper = [(35, 255, 240)]
    return _create_hsv_mask(hsv, lower, upper, min_sat=85, min_val=70, max_val=240)


def create_red_mask(hsv_image):
    lower = [(0, 75, 55), (170, 75, 55)]
    upper = [(10, 255, 240), (180, 255, 240)]
    return _create_hsv_mask(hsv_image, lower, upper, min_sat=80, min_val=55, max_val=240)


def create_blue_mask(hsv_image):
    lower = [(95, 75, 55)]
    upper = [(135, 255, 240)]
    return _create_hsv_mask(hsv_image, lower, upper, min_sat=80, min_val=55, max_val=240)


def create_yellow_mask(hsv_image):
    lower = [(18, 85, 70)]
    upper = [(35, 255, 240)]
    return _create_hsv_mask(hsv_image, lower, upper, min_sat=85, min_val=70, max_val=240)


def combine_masks(red_mask, blue_mask, yellow_mask):
    combined = cv2.bitwise_or(red_mask, blue_mask)
    combined = cv2.bitwise_or(combined, yellow_mask)
    return combined