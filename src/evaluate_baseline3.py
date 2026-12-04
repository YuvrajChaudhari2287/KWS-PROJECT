import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import BASELINE3_FEATURES_DIR, MODEL_BASELINE3


# =============================================================
# evaluate_baseline3.py  —  Evaluate Baseline 3 CNN
# =============================================================

model = tf.keras.models.load_model(MODEL_BASELINE3)

X_test = np.load(os.path.join(BASELINE3_FEATURES_DIR, "X_test.npy"))
y_test = np.load(os.path.join(BASELINE3_FEATURES_DIR, "y_test.npy"))
X_test = X_test[..., np.newaxis]

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

probabilities = model.predict(X_test, verbose=0).flatten()
predictions   = (probabilities >= 0.5).astype(int)

accuracy = np.mean(predictions == y_test)

print()
print("========== BASELINE 3 RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

cm = confusion_matrix(y_test, predictions, labels=[1, 0])
tp, fn, fp, tn = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

print()
print("Confusion Matrix:")
print(cm)
print()
print(f"YES TPR:               {tpr * 100:.2f}%")
print(f"False Activation Rate: {fpr * 100:.2f}%")
print()
print(f"TP={tp}  FN={fn}  FP={fp}  TN={tn}")
print()
print(classification_report(y_test, predictions, target_names=["UNKNOWN", "YES"]))