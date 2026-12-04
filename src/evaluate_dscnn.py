import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import BASELINE3_FEATURES_DIR, MODEL_DSCNN


# =============================================================
# evaluate_dscnn.py  —  Evaluate DS-CNN (FP32 Keras model)
# =============================================================

# ── Load model ───────────────────────────────────────────────
model = tf.keras.models.load_model(MODEL_DSCNN)

# ── Load test data ───────────────────────────────────────────
X_test = np.load(os.path.join(BASELINE3_FEATURES_DIR, "X_test.npy"))
y_test = np.load(os.path.join(BASELINE3_FEATURES_DIR, "y_test.npy"))
X_test = X_test[..., np.newaxis]

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# ── Predictions (batched — fast) ─────────────────────────────
p_yes       = model.predict(X_test, verbose=0).flatten()
predictions = (p_yes >= 0.5).astype(int)

# ── Metrics ──────────────────────────────────────────────────
accuracy = np.mean(predictions == y_test)

print()
print("========== DS-CNN RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

cm = confusion_matrix(y_test, predictions, labels=[1, 0])
tp, fn, fp, tn = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

print()
print("Confusion Matrix (rows=actual, cols=predicted):")
print("             Pred YES  Pred UNK")
print(f"Actual YES     {tp:5d}    {fn:5d}")
print(f"Actual UNK     {fp:5d}    {tn:5d}")
print()
print(f"YES TPR  (recall):     {tpr * 100:.2f}%")
print(f"False Activation Rate: {fpr * 100:.2f}%")
print()
print(classification_report(y_test, predictions, target_names=["UNKNOWN", "YES"]))