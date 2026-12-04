import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    BASELINE3_FEATURES_DIR, MODEL_DSCNN,
    INPUT_SHAPE, EPOCHS, BATCH_SIZE, LEARNING_RATE,
)


# =============================================================
# train_dscnn.py  —  DS-CNN-S: Depthwise-Separable CNN
#
# Architecture inspired by:
#   Zhang et al., "Hello Edge: Keyword Spotting on Microcontrollers"
#   arXiv:1711.07128
#
# Upgrades over previous baselines:
#   • 40 mel bands (was 13) — richer spectral information
#   • BatchNormalization after every conv — replaces need for CMVN
#   • 4 Depthwise-Separable blocks — 8–9× fewer MACs than Conv2D
#   • ReduceLROnPlateau + EarlyStopping — prevents overfitting
#
# Target: fits comfortably in STM32F4 flash (128 KB) when INT8-quantized
# =============================================================


# =========================
# LOAD DATA
# =========================

X_train = np.load(os.path.join(BASELINE3_FEATURES_DIR, "X_train.npy"))
y_train = np.load(os.path.join(BASELINE3_FEATURES_DIR, "y_train.npy"))
X_val   = np.load(os.path.join(BASELINE3_FEATURES_DIR, "X_validation.npy"))
y_val   = np.load(os.path.join(BASELINE3_FEATURES_DIR, "y_validation.npy"))

# Add channel dimension: (N, 40, 101) → (N, 40, 101, 1)
X_train = X_train[..., np.newaxis]
X_val   = X_val[..., np.newaxis]

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:  ", X_val.shape)
print("y_val:  ", y_val.shape)


# =========================
# DEPTHWISE-SEPARABLE BLOCK
# =========================

def ds_conv_block(x, filters, stride=(1, 1)):
    """
    One Depthwise-Separable Convolution block.

    Consists of:
      1. DepthwiseConv2D  (3×3, per-channel spatial filter)
      2. BatchNorm + ReLU
      3. Conv2D 1×1       (pointwise, mixes channels)
      4. BatchNorm + ReLU

    ~8× fewer multiply-accumulate operations than a standard Conv2D
    with the same number of filters.
    """
    # Depthwise
    x = layers.DepthwiseConv2D(
        (3, 3), strides=stride, padding="same", use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # Pointwise
    x = layers.Conv2D(
        filters, (1, 1), padding="same", use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    return x


# =========================
# MODEL DEFINITION
# =========================

inputs = layers.Input(shape=INPUT_SHAPE)

# ── Entry convolution ─────────────────────────────────────────
# A full Conv2D at the input to capture broad features.
# Stride (2,2) immediately halves spatial resolution, reducing cost.
x = layers.Conv2D(
    64, (10, 4), strides=(2, 2), padding="same", use_bias=False
)(inputs)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)

# ── DS-CNN blocks ─────────────────────────────────────────────
# 4 depthwise-separable blocks (DS-CNN-S configuration)
x = ds_conv_block(x, filters=64)
x = ds_conv_block(x, filters=64)
x = ds_conv_block(x, filters=64)
x = ds_conv_block(x, filters=64)

# ── Classifier ───────────────────────────────────────────────
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)                  # light regularisation
outputs = layers.Dense(1, activation=None)(x)

model = models.Model(inputs, outputs, name="ds_cnn_s")


# =========================
# COMPILE
# =========================

model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    metrics=[tf.keras.metrics.BinaryAccuracy(threshold=0.0)],
)


# =========================
# SUMMARY
# =========================

model.summary()


# =========================
# CALLBACKS
# =========================

cb = [
    callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    ),
    callbacks.ModelCheckpoint(
        MODEL_DSCNN,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    ),
]


# =========================
# TRAIN
# =========================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=cb,
)


# =========================
# SAVE
# =========================

# Best weights already saved by ModelCheckpoint callback.
# Reload to confirm the file is valid.
model = tf.keras.models.load_model(MODEL_DSCNN)
print()
print("========== DS-CNN-S TRAINING COMPLETE ==========")
print(f"Model saved to:  {MODEL_DSCNN}")
print(f"Parameters:      {model.count_params():,}")