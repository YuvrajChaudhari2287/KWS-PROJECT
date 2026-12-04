import os
import sys
import numpy as np

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import BASELINE0_DIR, LOGMEL_FEATURES_DIR
from features import extract_features_from_file


# =============================================================
# make_logmel_features.py
# Extract Log-Mel Spectrogram features from Baseline 0 dataset
# (same extractor as all other scripts — no more 32-band variant).
# Output: dataset/logmel_features/X_{split}.npy  +  y_{split}.npy
# =============================================================

DATASET = BASELINE0_DIR
OUTPUT  = LOGMEL_FEATURES_DIR

for split in ["train", "validation", "test"]:

    X = []
    y = []

    for label, class_name in enumerate(["unknown", "yes"]):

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
print("Log-mel feature extraction complete. Output:", OUTPUT)