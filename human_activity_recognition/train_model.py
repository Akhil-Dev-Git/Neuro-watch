import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, 
    VotingClassifier, GradientBoostingClassifier
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import pickle
import time

def train():
    print("=" * 60)
    print("  POSTURE CLASSIFIER — ALL 15 CLASSES (v5)")
    print("=" * 60)
    print("Loading data...")
    try:
        df = pd.read_csv("posture_dataset.csv")
    except FileNotFoundError:
        print("Error: posture_dataset.csv not found.")
        return

    print(f"\nClasses ({df['class'].nunique()}):")
    print(df['class'].value_counts())

    # Clean
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    print(f"Total samples after cleaning: {len(df)}")

    X = df.drop("class", axis=1)
    y = df["class"]

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print(f"\nFinal classes: {list(label_encoder.classes_)}")
    print(f"Features: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ── Train individual models + Voting Ensemble ────────────
    results = {}

    # 1. Random Forest 1500 trees
    name = "Random Forest (1500)"
    print(f"\n{'─' * 60}")
    print(f"  Training: {name}")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=1500, max_depth=None,
        min_samples_split=2, min_samples_leaf=1,
        max_features='sqrt', class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": rf, "accuracy": acc, "y_pred": y_pred,
                     "needs_scaling": False, "time": time.time()-t0}
    print(f"  ✓ Accuracy: {acc*100:.2f}%  ({results[name]['time']:.1f}s)")

    # 2. Extra Trees 1500 trees
    name = "Extra Trees (1500)"
    print(f"\n{'─' * 60}")
    print(f"  Training: {name}")
    t0 = time.time()
    et = ExtraTreesClassifier(
        n_estimators=1500, max_depth=None,
        min_samples_split=2, min_samples_leaf=1,
        max_features='sqrt', class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    et.fit(X_train, y_train)
    y_pred = et.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": et, "accuracy": acc, "y_pred": y_pred,
                     "needs_scaling": False, "time": time.time()-t0}
    print(f"  ✓ Accuracy: {acc*100:.2f}%  ({results[name]['time']:.1f}s)")

    # 3. Voting Ensemble (RF + ET soft voting)
    name = "Voting Ensemble (RF+ET)"
    print(f"\n{'─' * 60}")
    print(f"  Training: {name}")
    t0 = time.time()
    voting = VotingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(
                n_estimators=1000, max_features='sqrt',
                class_weight='balanced', random_state=42, n_jobs=-1
            )),
            ('et', ExtraTreesClassifier(
                n_estimators=1000, max_features='sqrt',
                class_weight='balanced', random_state=42, n_jobs=-1
            )),
        ],
        voting='soft',
        n_jobs=-1
    )
    voting.fit(X_train, y_train)
    y_pred = voting.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": voting, "accuracy": acc, "y_pred": y_pred,
                     "needs_scaling": False, "time": time.time()-t0}
    print(f"  ✓ Accuracy: {acc*100:.2f}%  ({results[name]['time']:.1f}s)")

    # ── Best model ───────────────────────────────────────────
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best = results[best_name]

    print(f"\n{'=' * 60}")
    print(f"  🏆 BEST MODEL: {best_name}")
    print(f"     Accuracy:  {best['accuracy']*100:.2f}%")
    print(f"     Time:      {best['time']:.1f}s")
    print(f"{'=' * 60}")

    print("\nClassification Report:")
    print(classification_report(
        y_test, best["y_pred"],
        target_names=label_encoder.classes_
    ))

    # Feature importances (if available)
    best_model = best["model"]
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        feat_imp = sorted(zip(X.columns, importances), key=lambda x: -x[1])[:20]
        print("\nTop 20 most important features:")
        for fname, imp in feat_imp:
            print(f"  {fname:35s} {imp:.4f}")

    # ── Save ─────────────────────────────────────────────────
    save_bundle = {
        "model": best_model,
        "scaler": scaler if best["needs_scaling"] else None,
        "label_encoder": label_encoder,
        "model_name": best_name,
        "accuracy": best["accuracy"],
        "classes": list(label_encoder.classes_),
        "needs_scaling": best["needs_scaling"],
        "feature_cols": list(X.columns),
    }

    with open("posture_model.pkl", "wb") as f:
        pickle.dump(save_bundle, f)

    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    print(f"\n✅ Saved to posture_model.pkl")
    print(f"   Model:   {best_name}")
    print(f"   Classes: {list(label_encoder.classes_)}")
    print(f"\n   Next: python verify_app.py")

if __name__ == "__main__":
    train()
