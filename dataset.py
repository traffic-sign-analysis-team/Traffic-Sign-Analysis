
import kagglehub
import cv2
import matplotlib.pyplot as plt
import random
from pathlib import Path


# Download the dataset from Kaggle
def download_dataset():
    path = kagglehub.dataset_download(
        "icebearogo/traffic-sign-detection-dataset"
    )

    print("Dataset path:", path)
    return Path(path)


# Find all image files in the dataset
def load_images(dataset_path):
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    images = [
        file for file in dataset_path.rglob("*")
        if file.is_file() and file.suffix.lower() in extensions
    ]

    print("Total images:", len(images))
    return images


# Display random images from the dataset
def show_samples(images, count=6):
    if not images:
        print("No images found.")
        return

    samples = random.sample(images, min(count, len(images)))

    plt.figure(figsize=(15, 8))

    for i, path in enumerate(samples):
        image = cv2.imread(str(path))

        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        plt.subplot(2, 3, i + 1)
        plt.imshow(image)
        plt.title(path.name, fontsize=8)
        plt.axis("off")

    plt.suptitle("Traffic Sign Dataset Samples")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    dataset_path = download_dataset()
    images = load_images(dataset_path)
    show_samples(images)
