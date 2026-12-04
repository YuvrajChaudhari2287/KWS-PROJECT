import numpy as np
import tensorflow as tf

# Load model
model = tf.keras.models.load_model(
    "models_baseline3.keras"
)

# Load test data
X_test = np.load(
    "dataset/features_baseline3/X_test.npy"
)

y_test = np.load(
    "dataset/features_baseline3/y_test.npy"
)

X_test = X_test[..., np.newaxis]

# Predictions
p_yes = model.predict(
    X_test,
    verbose=0
).flatten()

print()
print("========== BASELINE 3 THRESHOLD SWEEP ==========")

print(
    "Threshold | TPR    | FPR    | TP | FN | FP | TN"
)

print(
    "-------------------------------------------------------"
)

for threshold in np.arange(0.1, 1.0, 0.1):

    predictions = (
        p_yes >= threshold
    ).astype(int)

    # YES = 1
    tp = np.sum(
        (y_test == 1) &
        (predictions == 1)
    )

    fn = np.sum(
        (y_test == 1) &
        (predictions == 0)
    )

    fp = np.sum(
        (y_test == 0) &
        (predictions == 1)
    )

    tn = np.sum(
        (y_test == 0) &
        (predictions == 0)
    )

    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)

    print(
        f"{threshold:.1f}       | "
        f"{tpr:.2f}   | "
        f"{fpr:.2f}   | "
        f"{tp:2d} | "
        f"{fn:2d} | "
        f"{fp:2d} | "
        f"{tn:2d}"
    )