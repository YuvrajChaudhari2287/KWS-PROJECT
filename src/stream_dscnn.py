import os
import sys
import numpy as np
import librosa
import tensorflow as tf

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    MODEL_DSCNN, RAW_DIR,
    SAMPLE_RATE, WINDOW_SAMPLES, STREAM_HOP_SAMPLES, THRESHOLD, COOLDOWN_SEC,
)
from features import load_audio, extract_features


# =============================================================
# stream_dscnn.py  —  Sliding-window streaming demo (FP32)
#
# Fix vs original:
#   • Uses shared extract_features() — matches training exactly
#   • Uses shared config constants
# =============================================================

model = tf.keras.models.load_model(MODEL_DSCNN)

print("Model loaded.")
print(f"Threshold: {THRESHOLD}")
print(f"Window:    {WINDOW_SAMPLES / SAMPLE_RATE:.2f} second")
print(f"Hop:       {STREAM_HOP_SAMPLES / SAMPLE_RATE:.2f} second")


# =========================
# PROCESS ONE FILE
# =========================

def process_file(filepath, expected_label):
    print()
    print("=" * 40)
    print(f"File:     {filepath}")
    print(f"Expected: {expected_label}")

    audio = load_audio(filepath)
    detections = []

    for start in range(0, len(audio) - WINDOW_SAMPLES + 1, STREAM_HOP_SAMPLES):
        window   = audio[start : start + WINDOW_SAMPLES]
        features = extract_features(window)[np.newaxis, ..., np.newaxis]

        p_yes = float(model.predict(features, verbose=0)[0][0])

        time_sec = (start + WINDOW_SAMPLES) / SAMPLE_RATE
        detected = p_yes >= THRESHOLD

        print(
            f"{time_sec:6.2f}s | P(YES)={p_yes:.4f} | "
            f"{'DETECTED' if detected else '---'}"
        )

        if detected:
            detections.append(time_sec)

    print()
    print(f"Detections: {len(detections)}")
    if detections:
        print(f"Detection times: {detections}")

    return detections


# =========================
# FIND TEST FILES
# =========================

yes_dir     = os.path.join(RAW_DIR, "yes")
unknown_dir = os.path.join(RAW_DIR, "no")
if not os.path.exists(unknown_dir):
    unknown_dir = os.path.join(RAW_DIR, "unknown")

yes_files = [
    os.path.join(yes_dir, f)
    for f in os.listdir(yes_dir)
    if f.lower().endswith(".wav")
] if os.path.exists(yes_dir) else []

unknown_files = [
    os.path.join(unknown_dir, f)
    for f in os.listdir(unknown_dir)
    if f.lower().endswith(".wav")
] if os.path.exists(unknown_dir) else []

print()
print("========== STREAMING TEST ==========")
print(f"YES files:     {len(yes_files)}")
print(f"UNKNOWN files: {len(unknown_files)}")

for filepath in yes_files[:5]:
    process_file(filepath, "YES")

for filepath in unknown_files[:5]:
    process_file(filepath, "UNKNOWN")