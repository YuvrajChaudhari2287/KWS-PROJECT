import os
import sys
import random
import numpy as np
import tensorflow as tf

# Allow imports from project root (run from: KWS_Project/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_DSCNN_INT8,
    SAMPLE_RATE, WINDOW_SAMPLES, STREAM_HOP_SAMPLES, THRESHOLD, COOLDOWN_SEC,
)
from features import load_audio, extract_features


# =============================================================
# stream_benchmark_int8.py  —  Streaming benchmark (INT8 TFLite)
#
# Fixes vs original:
#   • Uses shared extract_features() — consistent with training
#   • YES block-index correctly converted to seconds (latency fix)
#   • random.seed() set for reproducibility
# =============================================================

YES_DIR = "dataset/raw/yes"
NEGATIVE_DIRS = [
    "dataset/raw/no",   "dataset/raw/zero",  "dataset/raw/one",
    "dataset/raw/two",  "dataset/raw/three", "dataset/raw/four",
    "dataset/raw/five", "dataset/raw/six",   "dataset/raw/seven",
    "dataset/raw/eight","dataset/raw/nine",
]

BLOCK_SEC = WINDOW_SAMPLES / SAMPLE_RATE   # 1.0 second per block
random.seed(42)


# ── Load INT8 model ──────────────────────────────────────────
print("Loading INT8 model...", flush=True)

interpreter = tf.lite.Interpreter(model_path=MODEL_DSCNN_INT8)
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_index  = input_details[0]["index"]
output_index = output_details[0]["index"]

input_scale,  input_zero  = input_details[0]["quantization"]
output_scale, output_zero = output_details[0]["quantization"]

print("Model loaded.", flush=True)
print(f"Input shape:          {input_details[0]['shape']}")
print(f"Input quantization:   scale={input_scale:.6f}  zero={input_zero}")
print(f"Output quantization:  scale={output_scale:.6f}  zero={output_zero}")


# ── Collect audio files ───────────────────────────────────────
print("Scanning audio files...", flush=True)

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


# ── INT8 prediction ───────────────────────────────────────────
def predict(audio: np.ndarray) -> float:
    """Run one 1-second audio clip through the INT8 model."""
    features = extract_features(audio)[np.newaxis, ..., np.newaxis]   # (1,40,101,1)

    # Quantise float → INT8
    input_int8 = np.round(features / input_scale + input_zero).clip(-128, 127).astype(np.int8)

    interpreter.set_tensor(input_index, input_int8)
    interpreter.invoke()

    output_int8 = interpreter.get_tensor(output_index)
    # Dequantise: float = (int8 - zero_point) * scale
    p_yes = (output_int8.astype(np.float32) - output_zero) * output_scale
    return float(p_yes.flat[0])


# ── Create synthetic stream ───────────────────────────────────
def create_stream():
    """
    20 one-second blocks; 3 YES clips at random positions.

    Returns
    -------
    stream    : np.ndarray
    yes_times : list[float]  — start times of YES clips in seconds
    """
    selected_negatives = random.sample(negative_files, 20)
    selected_yes       = random.sample(yes_files, 3)
    positions          = sorted(random.sample(range(20), 3))

    blocks    = []
    yes_times = []
    yes_index = 0

    for i in range(20):
        if i in positions:
            blocks.append(load_audio(selected_yes[yes_index]))
            yes_times.append(i * BLOCK_SEC)   # block index → seconds  ← BUG FIX
            yes_index += 1
        else:
            blocks.append(load_audio(selected_negatives[i]))

    return np.concatenate(blocks), yes_times


# ── Process one stream ────────────────────────────────────────
def process_stream(stream_audio, yes_times):
    detections          = []
    last_detection_time = -999.0

    for start in range(0, len(stream_audio) - WINDOW_SAMPLES + 1, STREAM_HOP_SAMPLES):
        window   = stream_audio[start : start + WINDOW_SAMPLES]
        p_yes    = predict(window)
        time_sec = start / SAMPLE_RATE

        if p_yes >= THRESHOLD and time_sec - last_detection_time >= COOLDOWN_SEC:
            detections.append((time_sec, p_yes))
            last_detection_time = time_sec

    # Match detections to YES words
    matched  = set()
    latencies = []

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

    false_count = len(detections) - len(matched)
    return len(matched), false_count, latencies


# ── Benchmark ────────────────────────────────────────────────
print()
print("=" * 40)
print("      INT8 STREAM BENCHMARK")
print("=" * 40)

total_yes         = 0
true_detections   = 0
false_activations = 0
all_latencies     = []

for stream_num in range(1, 11):
    print(f"\nStream {stream_num}/10...", flush=True)

    stream, yes_times = create_stream()
    matched, false_count, latencies = process_stream(stream, yes_times)

    total_yes         += len(yes_times)
    true_detections   += matched
    false_activations += false_count
    all_latencies.extend(latencies)

    print(
        f"  YES={len(yes_times)} | "
        f"Matched={matched} | "
        f"FalseActivations={false_count}",
        flush=True,
    )


# ── Final results ─────────────────────────────────────────────
print()
print("=" * 40)
print("          INT8 RESULTS")
print("=" * 40)

detection_rate = true_detections / total_yes * 100 if total_yes else 0

print(f"Total YES words:    {total_yes}")
print(f"True detections:    {true_detections}")
print(f"False activations:  {false_activations}")
print(f"Detection rate:     {detection_rate:.2f}%")

if all_latencies:
    print(f"Average latency:    {np.mean(all_latencies):.3f} s")
    print(f"Min latency:        {np.min(all_latencies):.3f} s")
    print(f"Max latency:        {np.max(all_latencies):.3f} s")