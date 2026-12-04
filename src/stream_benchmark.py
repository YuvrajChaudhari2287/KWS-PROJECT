import os
import sys
import random
import numpy as np
import tensorflow as tf

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    MODEL_DSCNN, RAW_DIR,
    SAMPLE_RATE, WINDOW_SAMPLES, STREAM_HOP_SAMPLES, THRESHOLD, COOLDOWN_SEC,
)
from features import load_audio, extract_features


# =============================================================
# stream_benchmark.py  —  Continuous-stream benchmark (FP32 DS-CNN)
#
# Fixes vs original:
#   • YES positions correctly converted from block-index → seconds
#     (was a latency calculation bug — YES at block 5 = 5.0 s, not 5)
#   • Uses shared extract_features() — consistent with training
#   • Uses shared config constants
#   • random.seed() set for reproducibility
# =============================================================

MODEL_PATH  = MODEL_DSCNN
YES_DIR     = os.path.join(RAW_DIR, "yes")
UNKNOWN_DIR = os.path.join(RAW_DIR, "no")

N_STREAMS      = 10
YES_PER_STREAM = 3
BLOCK_SEC      = WINDOW_SAMPLES / SAMPLE_RATE   # 1.0 second per block

random.seed(42)


# ── Load model ───────────────────────────────────────────────
model = tf.keras.models.load_model(MODEL_PATH)

print("DS-CNN loaded.")
print(f"Threshold:  {THRESHOLD}")
print(f"Window:     {BLOCK_SEC:.2f} s")
print(f"Hop:        {STREAM_HOP_SAMPLES / SAMPLE_RATE:.2f} s")


# ── Collect audio files ───────────────────────────────────────
yes_files = [
    os.path.join(YES_DIR, f)
    for f in os.listdir(YES_DIR)
    if f.lower().endswith(".wav")
]

unknown_files = [
    os.path.join(UNKNOWN_DIR, f)
    for f in os.listdir(UNKNOWN_DIR)
    if f.lower().endswith(".wav")
]

print(f"\nYES files:     {len(yes_files)}")
print(f"UNKNOWN files: {len(unknown_files)}")


# ── Feature extraction ────────────────────────────────────────
def extract_mfcc_for_window(audio):
    feats = extract_features(audio)
    return feats[np.newaxis, ..., np.newaxis]   # (1, 40, 101, 1)


# ── Create synthetic stream ───────────────────────────────────
def create_stream():
    """
    Build a synthetic stream of 20 one-second blocks.
    Insert YES_PER_STREAM "yes" clips at random positions.

    Returns
    -------
    stream_audio : np.ndarray  (20 * WINDOW_SAMPLES,)
    yes_times    : list[float]  — start times of YES clips in seconds
    """
    n_blocks  = 20
    blocks    = []
    yes_times = []

    for _ in range(n_blocks):
        path  = random.choice(unknown_files)
        audio = load_audio(path)
        blocks.append(audio)

    positions = sorted(random.sample(range(2, n_blocks - 2), YES_PER_STREAM))

    for i, pos in enumerate(positions):
        path  = random.choice(yes_files)
        audio = load_audio(path)
        blocks[pos] = audio
        # Convert block index → time in seconds  ← BUG FIX
        yes_times.append(pos * BLOCK_SEC)

    stream_audio = np.concatenate(blocks)
    return stream_audio, yes_times


# ── Process one stream ────────────────────────────────────────
def process_stream(stream_audio):
    detections          = []
    last_detection_time = -999.0

    for start in range(0, len(stream_audio) - WINDOW_SAMPLES + 1, STREAM_HOP_SAMPLES):
        window   = stream_audio[start : start + WINDOW_SAMPLES]
        features = extract_mfcc_for_window(window)

        p_yes    = float(model.predict(features, verbose=0)[0][0])
        time_sec = start / SAMPLE_RATE

        if p_yes >= THRESHOLD:
            if time_sec - last_detection_time >= COOLDOWN_SEC:
                detections.append((time_sec, p_yes))
                last_detection_time = time_sec

    return detections


# ── Benchmark ────────────────────────────────────────────────
print()
print("=" * 40)
print("  CONTINUOUS STREAM BENCHMARK (FP32)")
print("=" * 40)

total_yes        = 0
true_detections  = 0
false_activations = 0
latencies        = []

for stream_num in range(1, N_STREAMS + 1):

    stream_audio, yes_times = create_stream()
    detections              = process_stream(stream_audio)

    matched = set()

    for det_time, score in detections:

        best_index    = None
        best_distance = None

        for i, yes_time in enumerate(yes_times):
            # Detection is valid if it falls within ±1.25 s of the YES clip start
            distance = abs(det_time - yes_time)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index    = i

        if best_index is not None and best_distance <= 1.25 and best_index not in matched:
            matched.add(best_index)
            true_detections += 1
            latency = max(0.0, det_time - yes_times[best_index])
            latencies.append(latency)
        else:
            false_activations += 1

    total_yes += len(yes_times)

    print(
        f"Stream {stream_num:2d}: "
        f"YES={len(yes_times)} | "
        f"Detections={len(detections)} | "
        f"Matched={len(matched)}"
    )


# ── Results ──────────────────────────────────────────────────
print()
print("=" * 40)
print("          FINAL RESULTS")
print("=" * 40)

detection_rate = true_detections / total_yes if total_yes > 0 else 0

print(f"Total YES words:   {total_yes}")
print(f"True detections:   {true_detections}")
print(f"False activations: {false_activations}")
print(f"Detection rate:    {detection_rate * 100:.2f}%")

if latencies:
    print(f"Average latency:   {np.mean(latencies):.3f} s")
    print(f"Min latency:       {np.min(latencies):.3f} s")
    print(f"Max latency:       {np.max(latencies):.3f} s")