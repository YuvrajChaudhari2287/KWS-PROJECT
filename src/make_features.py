import os
import sys
import numpy as np

# Allow imports from project root (config.py, features.py)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import BASELINE0_DIR, FEATURES_DIR, CLASS_NAMES
from features import extract_features_from_file


# =============================================================
# make_features.py
# Extract Log-Mel Spectrogram features from Baseline 0 dataset.
# Output: dataset/features/X_{split}.npy  +  y_{split}.npy
# =============================================================

DATASET = BASELINE0_DIR
OUTPUT  = FEATURES_DIR

for split in ["train", "validation", "test"]:

    X = []
    y = []

    # LABEL CONVENTION: 0 = UNKNOWN, 1 = KEYWORD
    for label, class_name in enumerate(CLASS_NAMES):

        folder = os.path.join(DATASET, split, class_name)

        if not os.path.isdir(folder):
            print(f"WARNING: folder not found: {folder}")
            continue

        files = [f for f in os.listdir(folder) if f.lower().endswith(".wav")]

        print(f"  {split}/{class_name}: {len(files)} files")

        for filename in files:
            path = os.path.join(folder, filename)
            features = extract_features_from_file(path)
            X.append(features)
            y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    os.makedirs(OUTPUT, exist_ok=True)

    np.save(os.path.join(OUTPUT, f"X_{split}.npy"), X)
    np.save(os.path.join(OUTPUT, f"y_{split}.npy"), y)

    print(f"{split}: X={X.shape}  y={y.shape}")

print()
print("Feature extraction complete. Output:", OUTPUT)
