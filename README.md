
# Traffic Sign Shape and Color Analysis

## Project Overview

This project aims to detect and analyze traffic signs using classical digital image processing techniques. Traffic signs are identified based on their color and geometric shape characteristics.

## Objectives

- Detect traffic signs in road images.
- Analyze traffic sign colors and geometric shapes.
- Apply image preprocessing and segmentation techniques.
- Evaluate the performance of the detection algorithm.

## Dataset

[Traffic Sign Detection - Kaggle (barzansaeedpour)](https://www.kaggle.com/datasets/barzansaeedpour/traffic-sign-detection)

## Planned Methodology

1. Image Acquisition
2. Image Preprocessing
3. HSV Color Segmentation
4. Morphological Operations
5. Edge Detection
6. Contour Detection
7. Shape Analysis
8. Traffic Sign Detection
9. Performance Evaluation

## Technologies

- Python
- OpenCV
- NumPy
- Matplotlib
- Pandas
- KaggleHub

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Desktop UI (recommended):

```bash
python app.py
```

Interactive Matplotlib viewer (SPACE: next random image, Q: quit):

```bash
python detection.py
```

The detector is fully rule-based (OpenCV colour / shape analysis, no machine
learning). `detection.PARAMS["pipeline"]` selects `"dataset"` (default, see
`sign_candidates.py`) or `"legacy"` (original mask + template pipeline).

Performance evaluation against the dataset's YOLO labels (labels are used only
for scoring):

```bash
python evaluate.py --split train --start 300 --n 400 --save 20 --crops
python evaluate.py --split val --n 100
```

Visualizations are written to `eval_out/` (green = correct, red = false
positive, blue = ground truth).

| Pipeline | Precision | Recall | F1 |
|---|---|---|---|
| legacy (378 train images) | 0.14 | 0.24 | 0.18 |
| dataset (378 train images) | 0.70 | 0.71 | 0.71 |
| dataset (val, 25 images) | 0.72 | 0.68 | 0.70 |

## Project Status

The project is currently under development.

## Course

Digital Image Processing - Computer Engineering
