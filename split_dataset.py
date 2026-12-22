"""Split the images and labels into training and validation folders (80/20)."""

import os
import shutil

IMAGE_DIR = "dataset/images"
LABEL_DIR = "dataset/labels"
OUTPUT_DIR = "helmet_yolo_dataset"


def split_file_list(files, val_ratio=0.2, seed=42):
    """Return (train, val). Sorting first gives the same split on every system."""
    from sklearn.model_selection import train_test_split

    return train_test_split(sorted(files), test_size=val_ratio, random_state=seed)


def copy_files(images, split):
    for image in images:
        label = os.path.splitext(image)[0] + ".txt"
        shutil.copy(os.path.join(IMAGE_DIR, image),
                    os.path.join(OUTPUT_DIR, "images", split, image))
        if os.path.exists(os.path.join(LABEL_DIR, label)):
            shutil.copy(os.path.join(LABEL_DIR, label),
                        os.path.join(OUTPUT_DIR, "labels", split, label))


def main():
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            os.makedirs(os.path.join(OUTPUT_DIR, kind, split), exist_ok=True)

    images = [f for f in os.listdir(IMAGE_DIR)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    train, val = split_file_list(images)
    copy_files(train, "train")
    copy_files(val, "val")
    print(f"Dataset split completed: {len(train)} train, {len(val)} val.")


if __name__ == "__main__":
    main()
