"""
Build posture_dataset.csv from the image dataset in datasets/human_data/.
Processes each image through MediaPipe Pose to extract landmarks and features,
then saves them in the same CSV format used by collect_data.py.

Usage:
    python build_dataset_from_images.py                  # Process both train + test into one CSV
    python build_dataset_from_images.py --split          # Create separate train/test CSVs
    python build_dataset_from_images.py --max-per-class 200  # Limit images per class (faster testing)
"""

import cv2
import mediapipe as mp
import csv
import os
import sys
import argparse
import time
from feature_extraction import extract_advanced_features, get_feature_names

# Initialize MediaPipe Pose (static image mode for processing images)
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=2,          # Highest accuracy for static images
    min_detection_confidence=0.5
)

DATASET_DIR = os.path.join(os.path.dirname(__file__), "datasets", "human_data")
TRAIN_DIR = os.path.join(DATASET_DIR, "train_data")
TEST_DIR = os.path.join(DATASET_DIR, "test_data")

# Map folder names to clean class labels
CLASS_LABEL_MAP = {
    "calling": "calling",
    "clapping": "clapping",
    "cycling": "cycling",
    "dancing": "dancing",
    "drinking": "drinking",
    "eating": "eating",
    "fighting": "fighting",
    "hugging": "hugging",
    "laughing": "laughing",
    "listening_to_music": "listening_to_music",
    "running": "running",
    "sitting": "sitting",
    "sleeping": "sleeping",
    "texting": "texting",
    "using_laptop": "using_laptop",
}


def process_images(data_dir, class_name, max_images=None):
    """
    Process all images in a class directory and extract pose features.
    Returns a list of [class_name, feature1, feature2, ...] rows.
    """
    class_dir = os.path.join(data_dir, class_name)
    if not os.path.isdir(class_dir):
        print(f"  ⚠ Directory not found: {class_dir}")
        return []

    image_files = sorted([
        f for f in os.listdir(class_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
    ])

    if max_images:
        image_files = image_files[:max_images]

    rows = []
    skipped = 0

    for img_file in image_files:
        img_path = os.path.join(class_dir, img_file)
        try:
            image = cv2.imread(img_path)
            if image is None:
                skipped += 1
                continue

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            if results.pose_landmarks:
                features = extract_advanced_features(results.pose_landmarks.landmark)
                rows.append([class_name] + features)
            else:
                skipped += 1
        except Exception as e:
            skipped += 1
            continue

    return rows, skipped


def build_csv(output_path, data_dir, max_per_class=None):
    """
    Build a CSV file from all class directories in data_dir.
    """
    headers = ["class"] + get_feature_names()

    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith('.')
    ])

    if not classes:
        print(f"  ✗ No class directories found in {data_dir}")
        return 0

    total_rows = 0
    total_skipped = 0

    with open(output_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        for cls in classes:
            label = CLASS_LABEL_MAP.get(cls, cls)
            start = time.time()
            print(f"  Processing '{label}'...", end=" ", flush=True)

            rows, skipped = process_images(data_dir, cls, max_per_class)
            writer.writerows(rows)

            elapsed = time.time() - start
            total_rows += len(rows)
            total_skipped += skipped
            print(f"✓ {len(rows)} samples extracted, {skipped} skipped ({elapsed:.1f}s)")

    return total_rows, total_skipped


def main():
    parser = argparse.ArgumentParser(description="Build posture dataset CSV from image dataset")
    parser.add_argument('--split', action='store_true',
                        help='Create separate train/test CSVs instead of one combined CSV')
    parser.add_argument('--max-per-class', type=int, default=None,
                        help='Max images to process per class (useful for quick tests)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output CSV filename (default: posture_dataset.csv)')
    args = parser.parse_args()

    base_dir = os.path.dirname(__file__)

    print("=" * 60)
    print("  IMAGE DATASET → POSTURE CSV BUILDER")
    print("=" * 60)
    print(f"  Train images: {TRAIN_DIR}")
    print(f"  Test images:  {TEST_DIR}")
    if args.max_per_class:
        print(f"  Max per class: {args.max_per_class}")
    print("=" * 60)

    overall_start = time.time()

    if args.split:
        # Create separate train/test CSVs
        print("\n📁 Building TRAINING set...")
        train_csv = os.path.join(base_dir, "posture_dataset_train.csv")
        train_rows, train_skipped = build_csv(train_csv, TRAIN_DIR, args.max_per_class)

        print("\n📁 Building TEST set...")
        test_csv = os.path.join(base_dir, "posture_dataset_test.csv")
        test_rows, test_skipped = build_csv(test_csv, TEST_DIR, args.max_per_class)

        elapsed = time.time() - overall_start
        print("\n" + "=" * 60)
        print(f"  ✅ DONE in {elapsed:.1f}s")
        print(f"  Train: {train_rows} samples → {train_csv}")
        print(f"  Test:  {test_rows} samples → {test_csv}")
        print(f"  Total skipped (no pose detected): {train_skipped + test_skipped}")
        print("=" * 60)
    else:
        # Combined CSV
        output_csv = os.path.join(base_dir, args.output or "posture_dataset.csv")

        print("\n📁 Processing TRAINING images...")
        # Write train data first
        headers = ["class"] + get_feature_names()
        train_classes = sorted([
            d for d in os.listdir(TRAIN_DIR)
            if os.path.isdir(os.path.join(TRAIN_DIR, d)) and not d.startswith('.')
        ])
        test_classes = sorted([
            d for d in os.listdir(TEST_DIR)
            if os.path.isdir(os.path.join(TEST_DIR, d)) and not d.startswith('.')
        ])

        total_rows = 0
        total_skipped = 0

        with open(output_csv, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

            # Process train images
            for cls in train_classes:
                label = CLASS_LABEL_MAP.get(cls, cls)
                start = time.time()
                print(f"  Processing train/'{label}'...", end=" ", flush=True)
                rows, skipped = process_images(TRAIN_DIR, cls, args.max_per_class)
                writer.writerows(rows)
                elapsed_cls = time.time() - start
                total_rows += len(rows)
                total_skipped += skipped
                print(f"✓ {len(rows)} samples, {skipped} skipped ({elapsed_cls:.1f}s)")

            print("\n📁 Processing TEST images...")
            for cls in test_classes:
                label = CLASS_LABEL_MAP.get(cls, cls)
                start = time.time()
                print(f"  Processing test/'{label}'...", end=" ", flush=True)
                rows, skipped = process_images(TEST_DIR, cls, args.max_per_class)
                writer.writerows(rows)
                elapsed_cls = time.time() - start
                total_rows += len(rows)
                total_skipped += skipped
                print(f"✓ {len(rows)} samples, {skipped} skipped ({elapsed_cls:.1f}s)")

        elapsed = time.time() - overall_start
        print("\n" + "=" * 60)
        print(f"  ✅ DONE in {elapsed:.1f}s")
        print(f"  Total: {total_rows} samples → {output_csv}")
        print(f"  Skipped (no pose detected): {total_skipped}")
        print("=" * 60)
        print(f"\n  Next step: python train_model.py")


if __name__ == "__main__":
    main()
