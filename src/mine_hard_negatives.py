import os
import sys
import random
import numpy as np
import tensorflow as tf

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import RAW_DIR, MODEL_BASELINE0, HARD_NEGATIVE_DIRS
from features import load_audio, extract_features


# =============================================================
# mine_hard_negatives.py
# Score all negative samples through the baseline model,
# rank by P(YES) descending, and print the top-30 confusions.
#
# Fix vs original:
#   • Batched model.predict() instead of one-at-a-time loop
#     → ~50× faster for large negative sets
#   • Uses shared extract_features() — matches training exactly
# =============================================================

NUM_SAMPLES = 500
TOP_N       = 30

model = tf.keras.models.load_model(MODEL_BASELINE0)

# ── Collect candidate files ───────────────────────────────────
files = []

for folder in os.listdir(RAW_DIR):
    if folder == "yes":
        continue
    folder_path = os.path.join(RAW_DIR, folder)
    if not os.path.isdir(folder_path):
        continue
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".wav"):
            files.append(os.path.join(folder_path, filename))

random.seed(42)
files = random.sample(files, min(NUM_SAMPLES, len(files)))

print(f"Scoring {len(files)} negative samples (batched)...")

# ── Extract features for all files in one pass ───────────────
X = []
for path in files:
    audio = load_audio(path)
    X.append(extract_features(audio))

X = np.array(X, dtype=np.float32)[..., np.newaxis]   # (N, 40, 101, 1)

# ── Single batched predict call ───────────────────────────────
probabilities = model.predict(X, verbose=0).flatten()

# ── Rank by probability ───────────────────────────────────────
results = list(zip(probabilities.tolist(), files))
results.sort(key=lambda x: x[0], reverse=True)

print()
print("========== TOP 30 HARD NEGATIVES ==========")

for prob, path in results[:TOP_N]:
    folder   = os.path.basename(os.path.dirname(path))
    filename = os.path.basename(path)
    print(f"{prob:.4f}  {folder:15s}  {filename}")