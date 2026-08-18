"""
Hybrid Model Training: Pose Features + CNN Image Features (PyTorch)
====================================================================
Combines MediaPipe pose landmarks (212 features) with
MobileNetV2 image features (1280 features) for maximum accuracy.

Usage:
    python train_hybrid.py
"""

import os
import sys
import glob
import time
import pickle
import numpy as np
import pandas as pd
import cv2

import torch
import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# ── Config ───────────────────────────────────────────────────
TRAIN_DIR = "datasets/human_data/train_data"
TEST_DIR = "datasets/human_data/test_data"
CNN_CACHE = "cnn_features_cache.pkl"

# ── PyTorch MobileNetV2 Feature Extractor ────────────────────
class CNNFeatureExtractor:
    def __init__(self):
        print("  Loading MobileNetV2 (PyTorch)...")
        self.model = models.mobilenet_v2(weights='IMAGENET1K_V1')
        # Remove the classifier head, keep feature extractor
        self.model.classifier = torch.nn.Identity()
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        print("  ✓ MobileNetV2 loaded — output: 1280 features")
    
    def extract_batch(self, image_paths, batch_size=32):
        """Extract features from a list of image paths."""
        all_features = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_tensors = []
            
            for path in batch_paths:
                img = cv2.imread(path)
                if img is None:
                    # Create blank tensor
                    batch_tensors.append(torch.zeros(3, 224, 224))
                    continue
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                tensor = self.transform(img_rgb)
                batch_tensors.append(tensor)
            
            batch = torch.stack(batch_tensors)
            
            with torch.no_grad():
                features = self.model(batch).numpy()
            
            all_features.extend(features)
        
        return np.array(all_features)
    
    def extract_single(self, img_bgr):
        """Extract features from a single BGR image (for real-time)."""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(img_rgb).unsqueeze(0)
        with torch.no_grad():
            features = self.model(tensor).numpy()[0]
        return features


def extract_all_cnn_features(extractor):
    """Extract CNN features from all images, with caching."""
    
    if os.path.exists(CNN_CACHE):
        print(f"  Loading cached CNN features from {CNN_CACHE}...")
        with open(CNN_CACHE, 'rb') as f:
            cache = pickle.load(f)
        print(f"  ✓ Loaded {len(cache['paths'])} cached features")
        return cache
    
    print("\n" + "─" * 60)
    print("  EXTRACTING CNN FEATURES (one-time, ~10min)")
    print("─" * 60)
    
    all_paths = []
    all_labels = []
    all_splits = []
    
    for split_name, split_dir in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
        if not os.path.exists(split_dir):
            continue
        classes = sorted([d for d in os.listdir(split_dir)
                         if os.path.isdir(os.path.join(split_dir, d)) and not d.startswith('.')])
        for cls in classes:
            cls_dir = os.path.join(split_dir, cls)
            imgs = sorted(glob.glob(os.path.join(cls_dir, "*.jpg")))
            for img_path in imgs:
                all_paths.append(img_path)
                all_labels.append(cls)
                all_splits.append(split_name)
    
    total = len(all_paths)
    print(f"  Total images: {total}")
    
    batch_size = 32
    all_features = []
    t0 = time.time()
    
    for i in range(0, total, batch_size):
        batch_paths = all_paths[i:i+batch_size]
        batch_feats = extractor.extract_batch(batch_paths, batch_size=len(batch_paths))
        all_features.extend(batch_feats)
        
        done = i + len(batch_paths)
        if done % (batch_size * 50) < batch_size or done == total:
            elapsed = time.time() - t0
            pct = done / total * 100
            eta = (elapsed / done) * (total - done) if done > 0 else 0
            print(f"    {pct:5.1f}% ({done}/{total}) — {elapsed:.0f}s elapsed, ~{eta:.0f}s remaining")
    
    all_features = np.array(all_features)
    
    cache = {
        'features': all_features,
        'labels': all_labels,
        'splits': all_splits,
        'paths': all_paths,
    }
    with open(CNN_CACHE, 'wb') as f:
        pickle.dump(cache, f)
    print(f"  ✓ Cached {total} CNN features to {CNN_CACHE}")
    
    return cache


def build_pose_features(image_paths):
    """Extract pose features for images."""
    import mediapipe as mp_module
    from feature_extraction import extract_advanced_features, get_feature_names
    
    pose = mp_module.solutions.pose.Pose(
        static_image_mode=True, model_complexity=1, min_detection_confidence=0.5
    )
    feat_names = get_feature_names()
    
    print(f"\n  Extracting pose features for {len(image_paths)} images...")
    
    all_features = []
    valid_indices = []
    t0 = time.time()
    
    for idx, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None:
            continue
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = pose.process(img_rgb)
        
        if results.pose_landmarks:
            features = extract_advanced_features(results.pose_landmarks.landmark)
            all_features.append(features)
            valid_indices.append(idx)
        
        if (idx + 1) % 2000 == 0:
            elapsed = time.time() - t0
            print(f"    {idx+1}/{len(image_paths)} — {len(valid_indices)} valid ({elapsed:.0f}s)")
    
    pose.close()
    
    pose_df = pd.DataFrame(all_features, columns=feat_names)
    print(f"  ✓ {len(valid_indices)} images with valid pose ({time.time()-t0:.0f}s)")
    
    return pose_df, valid_indices


def train():
    print("=" * 60)
    print("  HYBRID MODEL: Pose + CNN (MobileNetV2)")
    print("=" * 60)
    
    t_start = time.time()
    
    # Load CNN extractor
    extractor = CNNFeatureExtractor()
    
    # Extract CNN features (cached after first run)
    cache = extract_all_cnn_features(extractor)
    
    cnn_features = cache['features']
    labels = cache['labels']
    splits = cache['splits']
    paths = cache['paths']
    
    print(f"\n  CNN features shape: {cnn_features.shape}")
    
    # Extract pose features
    pose_df, valid_indices = build_pose_features(paths)
    
    # Filter to valid indices
    cnn_valid = cnn_features[valid_indices]
    labels_valid = np.array([labels[i] for i in valid_indices])
    splits_valid = np.array([splits[i] for i in valid_indices])
    
    print(f"\n  Valid samples: {len(valid_indices)}")
    print(f"  CNN features:  {cnn_valid.shape[1]}")
    print(f"  Pose features: {pose_df.shape[1]}")
    
    # Combine
    cnn_col_names = [f"cnn_{i}" for i in range(cnn_valid.shape[1])]
    cnn_df = pd.DataFrame(cnn_valid, columns=cnn_col_names)
    
    pose_df = pose_df.reset_index(drop=True)
    cnn_df = cnn_df.reset_index(drop=True)
    
    X_combined = pd.concat([pose_df, cnn_df], axis=1)
    X_combined = X_combined.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    total_features = X_combined.shape[1]
    print(f"  Combined features: {total_features}")
    
    # Labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels_valid)
    
    print(f"\n  Classes ({len(label_encoder.classes_)}):")
    for cls in label_encoder.classes_:
        count = int(np.sum(labels_valid == cls))
        print(f"    {cls:25s} {count}")
    
    # Split using original train/test
    train_mask = splits_valid == 'train'
    test_mask = splits_valid == 'test'
    
    X_train = X_combined.loc[train_mask].values
    X_test = X_combined.loc[test_mask].values
    y_train = y[train_mask]
    y_test = y[test_mask]
    
    print(f"\n  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    
    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # ── Train models ─────────────────────────────────────────
    results = {}
    
    for name, clf, scaled in [
        ("ExtraTrees Hybrid (1500)", ExtraTreesClassifier(
            n_estimators=1500, max_features='sqrt',
            class_weight='balanced', random_state=42, n_jobs=-1
        ), False),
        ("RandomForest Hybrid (1500)", RandomForestClassifier(
            n_estimators=1500, max_features='sqrt',
            class_weight='balanced', random_state=42, n_jobs=-1
        ), False),
    ]:
        print(f"\n{'─' * 60}")
        print(f"  Training: {name}")
        t0 = time.time()
        
        X_tr = X_train_s if scaled else X_train
        X_te = X_test_s if scaled else X_test
        
        clf.fit(X_tr, y_train)
        y_pred = clf.predict(X_te)
        acc = accuracy_score(y_test, y_pred)
        elapsed = time.time() - t0
        
        results[name] = {"model": clf, "acc": acc, "y_pred": y_pred,
                         "scaled": scaled, "time": elapsed}
        print(f"  ✓ Accuracy: {acc*100:.2f}%  ({elapsed:.1f}s)")
    
    # ── Best ─────────────────────────────────────────────────
    best_name = max(results, key=lambda k: results[k]["acc"])
    best = results[best_name]
    
    print(f"\n{'=' * 60}")
    print(f"  🏆 BEST: {best_name}")
    print(f"     Accuracy:  {best['acc']*100:.2f}%")
    print(f"     Total:     {time.time()-t_start:.0f}s")
    print(f"{'=' * 60}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, best["y_pred"],
                                target_names=label_encoder.classes_))
    
    # Save
    feature_cols = list(X_combined.columns)
    pose_cols = list(pose_df.columns)
    
    save_bundle = {
        "model": best["model"],
        "scaler": scaler if best["scaled"] else None,
        "label_encoder": label_encoder,
        "model_name": best_name,
        "accuracy": best["acc"],
        "classes": list(label_encoder.classes_),
        "needs_scaling": best["scaled"],
        "feature_cols": feature_cols,
        "pose_feature_cols": pose_cols,
        "cnn_feature_cols": cnn_col_names,
        "is_hybrid": True,
    }
    
    with open("posture_model.pkl", "wb") as f:
        pickle.dump(save_bundle, f)
    
    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)
    
    print(f"\n✅ Saved hybrid model to posture_model.pkl")
    print(f"   Pose features:  {len(pose_cols)}")
    print(f"   CNN features:   {len(cnn_col_names)}")
    print(f"   Total:          {len(feature_cols)}")
    print(f"   Classes:        {list(label_encoder.classes_)}")

if __name__ == "__main__":
    train()
