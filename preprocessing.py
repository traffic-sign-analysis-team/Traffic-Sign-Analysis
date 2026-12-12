import cv2
import matplotlib.pyplot as plt
import random

from dataset import download_dataset, load_images


def apply_gaussian_blur(image):
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    return blurred


def convert_to_grayscale(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


def apply_contrast_stretching(image):
    enhanced = cv2.normalize(
        image, None, 0, 255, cv2.NORM_MINMAX
    )
    return enhanced


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_enhanced = clahe.apply(l_channel)
        merged = cv2.merge((l_enhanced, a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    return clahe.apply(image)


def show_preprocessing(image):
    blurred = apply_gaussian_blur(image)
    gray = convert_to_grayscale(blurred)
    clahe_gray = apply_clahe(gray)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB))
    plt.title("Gaussian Blur")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(gray, cmap="gray", vmin=0, vmax=255)
    plt.title("Grayscale Image")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(clahe_gray, cmap="gray", vmin=0, vmax=255)
    plt.title("CLAHE Enhanced")
    plt.axis("off")

    plt.suptitle("Image Preprocessing")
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
            show_preprocessing(image)
        else:
            print("Image could not be loaded.")
    else:
        print("No images found.")