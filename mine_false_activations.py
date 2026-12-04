import os
import sys
import numpy as np
import tensorflow as tf

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MODEL_DSCNN_INT8
from features import load_audio, extract_features


# =============================================================
# mine_false_activations.py
# Score all negative samples through the DS-CNN model,
# rank by P(YES) descending, and display the worst offenders.
#
# Fix vs original:
#   • Uses shared extract_features() — matches training exactly
#   • Batched predict() calls — much faster
# =============================================================

NEGATIVE_DIRS = [
    "dataset/raw/no",   "dataset/raw/zero",  "dataset/raw/one",
    "dataset/raw/two",  "dataset/raw/three", "dataset/raw/four",
    "dataset/raw/five", "dataset/raw/six",   "dataset/raw/seven",
    "dataset/raw/eight","dataset/raw/nine",
]

TOP_N = 30

# Use FP32 model for analysis (more precise than INT8 for debugging)
FP32_MODEL = "models_dscnn.keras"


# ── Load model ───────────────────────────────────────────────
print("Loading model...", flush=True)
model = tf.keras.models.load_model(FP32_MODEL)
print("Model loaded.", flush=True)


# ── Collect all negative files ────────────────────────────────
all_files = []

for directory in NEGATIVE_DIRS:
    if not os.path.exists(directory):
        continue
    for f in os.listdir(directory):
        if f.lower().endswith(".wav"):
            all_files.append(os.path.join(directory, f))

print(f"Negative files found: {len(all_files)}", flush=True)


# ── Extract features in one pass ─────────────────────────────
X = []
valid_files = []

for i, path in enumerate(all_files):
    try:
        audio = load_audio(path)
        X.append(extract_features(audio))
        valid_files.append(path)
    except Exception as e:
        print(f"Skipping {path}: {e}")

    if (i + 1) % 200 == 0:
        print(f"Loaded {i + 1}/{len(all_files)} files...", flush=True)

X = np.array(X, dtype=np.float32)[..., np.newaxis]   # (N, 40, 101, 1)
print(f"Feature array: {X.shape}", flush=True)


# ── Batched prediction ────────────────────────────────────────
print("Running batched prediction...", flush=True)
probabilities = model.predict(X, batch_size=64, verbose=1).flatten()


# ── Sort and display ──────────────────────────────────────────
results = sorted(zip(probabilities.tolist(), valid_files), reverse=True)

print()
print("=" * 70)
print("        TOP FALSE-ACTIVATION CANDIDATES")
print("=" * 70)

for i, (score, path) in enumerate(results[:TOP_N], start=1):
    print(f"{i:02d}. P(YES)={score:.4f} | {path}")


# ── Summary ───────────────────────────────────────────────────
print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Negative files scanned:     {len(results)}")
print(f"P(YES) >= 0.5 (false act.): {sum(p >= 0.5 for p, _ in results)}")
print(f"P(YES) >= 0.7:              {sum(p >= 0.7 for p, _ in results)}")
print(f"P(YES) >= 0.8:              {sum(p >= 0.8 for p, _ in results)}")
print(f"P(YES) >= 0.9:              {sum(p >= 0.9 for p, _ in results)}")