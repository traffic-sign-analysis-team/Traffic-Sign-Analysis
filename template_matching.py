import cv2
import numpy as np
from pathlib import Path

from preprocessing import apply_clahe, convert_to_grayscale


def load_templates(templates_dir="templates"):
    path = Path(templates_dir)
    if not path.exists() or not path.is_dir():
        return []

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    templates = []

    for file in sorted(path.iterdir()):
        if not file.is_file() or file.suffix.lower() not in extensions:
            continue

        image = cv2.imread(str(file))
        if image is None:
            continue

        enhanced = apply_clahe(image)
        gray = convert_to_grayscale(enhanced)
        resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

        templates.append({
            "name": file.stem,
            "image": resized
        })

    return templates


def match_candidate_with_templates(roi, templates, threshold=0.35):
    if roi is None or roi.size == 0 or not templates:
        return True, 0.0, None

    enhanced = apply_clahe(roi)
    gray = convert_to_grayscale(enhanced)
    candidate_resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

    best_score = -1.0
    best_name = None

    for template in templates:
        result = cv2.matchTemplate(
            candidate_resized,
            template["image"],
            cv2.TM_CCOEFF_NORMED
        )
        _, max_val, _, _ = cv2.minMaxLoc(result)

        if max_val > best_score:
            best_score = float(max_val)
            best_name = template["name"]

    return best_score >= threshold, best_score, best_name