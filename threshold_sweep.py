import os
import sys
import random
import numpy as np
import tensorflow as tf

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_DSCNN,
    SAMPLE_RATE, WINDOW_SAMPLES, STREAM_HOP_SAMPLES, COOLDOWN_SEC,
)
from features import load_audio, extract_features


# =============================================================
# threshold_sweep.py  —  Threshold sweep on FP32 DS-CNN
#
# Evaluates detection_rate and false_activations at 5 thresholds.
# Fix vs original: uses shared extract_features() — consistent
# with training features. random.seed() for reproducibility.
# =============================================================

THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]

YES_DIR = "dataset/raw/yes"
NEGATIVE_DIRS = [
    "dataset/raw/no",   "dataset/raw/zero",  "dataset/raw/one",
    "dataset/raw/two",  "dataset/raw/three", "dataset/raw/four",
    "dataset/raw/five", "dataset/raw/six",   "dataset/raw/seven",
    "dataset/raw/eight","dataset/raw/nine",
]

BLOCK_SEC = WINDOW_SAMPLES / SAMPLE_RATE
random.seed(42)


# ── Load model ───────────────────────────────────────────────
print("Loading model...", flush=True)
model = tf.keras.models.load_model(MODEL_DSCNN)
print("Model loaded.", flush=True)


# ── Collect files ─────────────────────────────────────────────
print("Scanning files...", flush=True)

yes_files = [
    os.path.join(YES_DIR, f)
    for f in os.listdir(YES_DIR)
    if f.lower().endswith(".wav")
]

negative_files = []
for directory in NEGATIVE_DIRS:
    if not os.path.exists(directory):
        continue
    for f in os.listdir(directory):
        if f.lower().endswith(".wav"):
            negative_files.append(os.path.join(directory, f))

print(f"YES files:      {len(yes_files)}")
print(f"Negative files: {len(negative_files)}")


# ── Predict one window ────────────────────────────────────────
def predict(audio: np.ndarray) -> float:
    features = extract_features(audio)[np.newaxis, ..., np.newaxis]
    return float(model.predict(features, verbose=0)[0][0])


# ── Create stream ─────────────────────────────────────────────
def create_stream():
    selected_negatives = random.sample(negative_files, 20)
    selected_yes       = random.sample(yes_files, 3)
    positions          = sorted(random.sample(range(20), 3))

    blocks    = []
    yes_times = []
    yes_index = 0

    for i in range(20):
        if i in positions:
            blocks.append(load_audio(selected_yes[yes_index]))
            yes_times.append(i * BLOCK_SEC)   # ← block index → seconds
            yes_index += 1
        else:
            blocks.append(load_audio(selected_negatives[i]))

    return np.concatenate(blocks), yes_times


# ── Process stream at a given threshold ───────────────────────
def process_stream(stream_audio, threshold):
    detections          = []
    last_detection_time = -999.0

    for start in range(0, len(stream_audio) - WINDOW_SAMPLES + 1, STREAM_HOP_SAMPLES):
        window   = stream_audio[start : start + WINDOW_SAMPLES]
        p_yes    = predict(window)
        time_sec = start / SAMPLE_RATE

        if p_yes >= threshold and time_sec - last_detection_time >= COOLDOWN_SEC:
            detections.append((time_sec, p_yes))
            last_detection_time = time_sec

    return detections


# ── Evaluate one stream ───────────────────────────────────────
def evaluate_stream(stream, yes_times, threshold):
    detections = process_stream(stream, threshold)
    matched    = set()
    latencies  = []

    for yes_time in yes_times:
        best_index    = None
        best_distance = None
        for i, (det_time, _) in enumerate(detections):
            if i in matched:
                continue
            distance = abs(det_time - yes_time)
            if distance <= 1.0 and (best_distance is None or distance < best_distance):
                best_distance = distance
                best_index    = i
        if best_index is not None:
            matched.add(best_index)
            latencies.append(max(0.0, detections[best_index][0] - yes_time))

    false_activations = len(detections) - len(matched)
    return len(matched), false_activations, latencies


# ── Pre-generate streams ──────────────────────────────────────
print()
print("Creating benchmark streams...", flush=True)

streams = []
for i in range(10):
    print(f"  Creating stream {i + 1}/10...", flush=True)
    streams.append(create_stream())


# ── Threshold sweep ───────────────────────────────────────────
print()
print("=" * 70)
print("                   THRESHOLD SWEEP")
print("=" * 70)

for threshold in THRESHOLDS:

    total_yes   = 0
    total_matched = 0
    total_false = 0
    all_latencies = []

    for stream, yes_times in streams:
        matched, false_count, latencies = evaluate_stream(
            stream, yes_times, threshold
        )
        total_yes     += len(yes_times)
        total_matched += matched
        total_false   += false_count
        all_latencies.extend(latencies)

    detection_rate = total_matched / total_yes * 100 if total_yes else 0
    avg_latency    = np.mean(all_latencies) if all_latencies else 0

    print()
    print(f"Threshold:       {threshold:.1f}")
    print(f"Detection rate:  {detection_rate:.2f}%")
    print(f"False activations: {total_false}")
    print(f"Average latency: {avg_latency:.3f} s")


print()
print("=" * 70)
print("                     DONE")
print("=" * 70)