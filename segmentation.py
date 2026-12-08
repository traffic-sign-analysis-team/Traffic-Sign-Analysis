
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

from dataset import download_dataset, load_images
from preprocessing import apply_gaussian_blur


# Convert the image from BGR to HSV
def convert_to_hsv(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


# Create a mask for red traffic signs
def create_red_mask(hsv):

    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([179, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    return cv2.bitwise_or(mask1, mask2)


# Create a mask for blue traffic signs
def create_blue_mask(hsv):

    lower_blue = np.array([100, 70, 50])
    upper_blue = np.array([130, 255, 255])

    return cv2.inRange(hsv, lower_blue, upper_blue)


# Create a mask for yellow traffic signs
def create_yellow_mask(hsv):

    lower_yellow = np.array([20, 70, 50])
    upper_yellow = np.array([35, 255, 255])

    return cv2.inRange(hsv, lower_yellow, upper_yellow)


# Combine all color masks
def combine_masks(red_mask, blue_mask, yellow_mask):

    combined = cv2.bitwise_or(red_mask, blue_mask)
    combined = cv2.bitwise_or(combined, yellow_mask)

    return combined


# Display segmentation results
def show_segmentation(image):

    blurred = apply_gaussian_blur(image)
    hsv = convert_to_hsv(blurred)

    red_mask = create_red_mask(hsv)
    blue_mask = create_blue_mask(hsv)
    yellow_mask = create_yellow_mask(hsv)

    combined_mask = combine_masks(
        red_mask, blue_mask, yellow_mask
    )

    segmented = cv2.bitwise_and(
        image, image, mask=combined_mask
    )

    plt.figure(figsize=(15, 9))

    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(red_mask, cmap="gray", vmin=0, vmax=255)
    plt.title("Red Mask")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.imshow(blue_mask, cmap="gray", vmin=0, vmax=255)
    plt.title("Blue Mask")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(yellow_mask, cmap="gray", vmin=0, vmax=255)
    plt.title("Yellow Mask")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(combined_mask, cmap="gray", vmin=0, vmax=255)
    plt.title("Combined Mask")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
    plt.title("Segmented Image")
    plt.axis("off")

    plt.suptitle("HSV Color Segmentation")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    dataset_path = download_dataset()
    images = load_images(dataset_path)

    if images:
        image_path = random.choice(images)
        image = cv2.imread(str(image_path))

        if image is not None:
            print("Selected image:", image_path.name)
            show_segmentation(image)
        else:
            print("Image could not be loaded.")
    else:
        print("No images found.")
