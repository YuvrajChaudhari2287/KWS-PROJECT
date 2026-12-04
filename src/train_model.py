import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    FEATURES_DIR, MODEL_BASELINE0,
    INPUT_SHAPE, EPOCHS, BATCH_SIZE, LEARNING_RATE,
)


# =============================================================
# train_model.py  —  Baseline 0: Simple CNN
# Features: Log-Mel (40 × 101)  Dataset: dataset/features/
# =============================================================

# ── Load data ────────────────────────────────────────────────
X_train = np.load(os.path.join(FEATURES_DIR, "X_train.npy"))
y_train = np.load(os.path.join(FEATURES_DIR, "y_train.npy"))
X_val   = np.load(os.path.join(FEATURES_DIR, "X_validation.npy"))
y_val   = np.load(os.path.join(FEATURES_DIR, "y_validation.npy"))
X_test  = np.load(os.path.join(FEATURES_DIR, "X_test.npy"))
y_test  = np.load(os.path.join(FEATURES_DIR, "y_test.npy"))

# Add channel dimension: (N, H, W) → (N, H, W, 1)
X_train = X_train[..., np.newaxis]
X_val   = X_val[..., np.newaxis]
X_test  = X_test[..., np.newaxis]

print("Training data:  ", X_train.shape)
print("Validation data:", X_val.shape)
print("Test data:      ", X_test.shape)

# ── Model ────────────────────────────────────────────────────
model = models.Sequential([
    layers.Input(shape=INPUT_SHAPE),

    layers.Conv2D(16, (3, 3), padding="same"),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(32, (3, 3), padding="same"),
    layers.BatchNormalization(),
    layers.Activation("relu"),

    layers.GlobalAveragePooling2D(),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
], name="baseline0_cnn")

model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ── Callbacks ────────────────────────────────────────────────
cb = [
    callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    ),
    callbacks.ModelCheckpoint(
        MODEL_BASELINE0, monitor="val_loss", save_best_only=True
    ),
    callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
    ),
]

# ── Train ────────────────────────────────────────────────────
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=cb,
)

# ── Evaluate ─────────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test, verbose=1)
print()
print(f"Test accuracy: {acc * 100:.2f}%")
print(f"Model saved to: {MODEL_BASELINE0}")