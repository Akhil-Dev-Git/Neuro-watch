import os
import cv2
import numpy as np

def resize_and_pad(img, target_size=640):
    h, w = img.shape[:2]
    # Calculate scale
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    # Resize keeping aspect ratio
    resized = cv2.resize(img, (new_w, new_h))
    
    # Pad to square
    top = (target_size - new_h) // 2
    bottom = target_size - new_h - top
    left = (target_size - new_w) // 2
    right = target_size - new_w - left
    
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return padded

def process_directory(base_dir):
    if not os.path.exists(base_dir):
        return
    for root, _, files in os.walk(base_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp')):
                path = os.path.join(root, f)
                try:
                    img = cv2.imread(path)
                    if img is None: continue
                    padded = resize_and_pad(img, 640)
                    cv2.imwrite(path, padded)
                    print(f"Resized: {path}")
                except Exception as e:
                    print(f"Error on {path}: {e}")

if __name__ == "__main__":
    train_dir = os.path.join("datasets", "human_data", "train_data")
    test_dir = os.path.join("datasets", "human_data", "test_data")
    print("Processing Train Data...")
    process_directory(train_dir)
    print("Processing Test Data...")
    process_directory(test_dir)
    print("Done formatting dataset to 640x640.")
