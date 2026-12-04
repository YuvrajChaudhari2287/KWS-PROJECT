import os
import sys
import numpy as np

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import BASELINE3_DIR, BASELINE3_FEATURES_DIR, CLASS_NAMES
from features import extract_features_from_file


# =============================================================
# make_baseline3_features.py
# Extract Log-Mel features from Baseline 3 dataset.
# Output: dataset/features_baseline3/X_{split}.npy  +  y_{split}.npy
#
# LABEL CONVENTION (enforced in config.py):
#   0 = UNKNOWN   1 = KEYWORD
# =============================================================

DATASET = BASELINE3_DIR
OUTPUT  = BASELINE3_FEATURES_DIR

os.makedirs(OUTPUT, exist_ok=True)

for split in ["train", "validation", "test"]:

    print()
    print(f"========== {split.upper()} ==========")

    X = []
    y = []

    # IMPORTANT: enumerate order matches label convention
    for label, class_name in enumerate(CLASS_NAMES):

        class_dir = os.path.join(DATASET, split, class_name)

        if not os.path.isdir(class_dir):
            print(f"WARNING: folder not found: {class_dir}")
            continue

        files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith(".wav")
        ]

        print(f"  {class_name}: {len(files)} files")

        for filename in files:
            filepath = os.path.join(class_dir, filename)
            features = extract_features_from_file(filepath)
            X.append(features)
            y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    np.save(os.path.join(OUTPUT, f"X_{split}.npy"), X)
    np.save(os.path.join(OUTPUT, f"y_{split}.npy"), y)

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")


print()
print("========== COMPLETE ==========")
print(f"Features saved to: {OUTPUT}")