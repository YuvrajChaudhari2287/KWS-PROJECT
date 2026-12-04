import os
import sys
import numpy as np
import tensorflow as tf

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import BASELINE3_FEATURES_DIR, MODEL_DSCNN, MODEL_DSCNN_INT8, CALIBRATION_SAMPLES


# =============================================================
# quantize_dscnn.py  —  Post-Training INT8 Quantization
#
# Converts models_dscnn.keras → models_dscnn_int8.tflite
# Uses 500 representative calibration samples (was 200).
# Full integer quantization (inputs AND outputs are INT8).
# =============================================================

# ── Load calibration data ─────────────────────────────────────
X_train = np.load(os.path.join(BASELINE3_FEATURES_DIR, "X_train.npy"))
X_train = X_train[..., np.newaxis].astype(np.float32)

print(f"Calibration data: {X_train.shape}  (using first {CALIBRATION_SAMPLES} samples)")

# ── Load model ───────────────────────────────────────────────
model = tf.keras.models.load_model(MODEL_DSCNN)
model.summary()

# ── Representative dataset ────────────────────────────────────
# TFLite uses these samples to determine the optimal INT8
# scale and zero-point for every layer's activations.
def representative_dataset():
    n = min(CALIBRATION_SAMPLES, len(X_train))
    for i in range(n):
        yield [X_train[i : i + 1]]


# ── Converter ────────────────────────────────────────────────
converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimizations = [tf.lite.Optimize.DEFAULT]

converter.representative_dataset = representative_dataset

# Force FULL integer quantization — weights AND activations INT8
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

# Force INT8 input/output so no float conversion is needed on MCU
converter.inference_input_type  = tf.int8
converter.inference_output_type = tf.int8


# ── Convert ──────────────────────────────────────────────────
print()
print("Converting to INT8 TFLite...")
tflite_model = converter.convert()


# ── Save ─────────────────────────────────────────────────────
with open(MODEL_DSCNN_INT8, "wb") as f:
    f.write(tflite_model)

print()
print("========== INT8 QUANTIZATION COMPLETE ==========")
print(f"Model saved to: {MODEL_DSCNN_INT8}")
print(f"Model size:     {len(tflite_model) / 1024:.2f} KB")
print()
print("Next step: run src/evaluate_dscnn_int8.py to verify accuracy.")