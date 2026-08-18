import csv
import random
import os
from feature_extraction import get_feature_names

headers = ["class"] + get_feature_names()
classes = ["standing", "sitting", "walking"]
num_samples_per_class = 200

print("Generating dummy posture_dataset.csv with new features...")
with open("posture_dataset.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    for c in classes:
        for _ in range(num_samples_per_class):
            # random float values between 0.0 and 1.0 for the dummy features
            row = [c] + [random.random() for _ in range(len(headers) - 1)]
            writer.writerow(row)
print("Dummy data generation complete!")
