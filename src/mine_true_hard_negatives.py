import os
import random
import numpy as np
import librosa
import tensorflow as tf

# =========================
# SETTINGS
# =========================

MODEL_PATH = "models_baseline0.keras"

DATASET_DIR = "dataset/raw"

N_SAMPLES = 500

SR = 16000
DURATION = 1.0
N_SAMPLES_AUDIO = 16000

N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 160

# =========================
# LOAD MODEL
# =========================

model = tf.keras.models.load_model(MODEL_PATH)

# =========================
# FIND NON-YES AUDIO
# =========================

audio_files = []

for root, dirs, files in os.walk(DATASET_DIR):

    # Don't use YES samples
    if os.path.basename(root).lower() == "yes":
        continue

    for file in files:
        if file.lower().endswith(".wav"):
            audio_files.append(os.path.join(root, file))

random.seed(42)
random.shuffle(audio_files)

audio_files = audio_files[:N_SAMPLES]

print(f"Testing {len(audio_files)} non-YES samples...")

# =========================
# FEATURE EXTRACTION
# =========================

results = []

for i, filepath in enumerate(audio_files):

    try:
        audio, _ = librosa.load(
            filepath,
            sr=SR,
            mono=True
        )

        # Force 1 second
        if len(audio) < N_SAMPLES_AUDIO:
            audio = np.pad(
                audio,
                (0, N_SAMPLES_AUDIO - len(audio))
            )
        else:
            audio = audio[:N_SAMPLES_AUDIO]

        # MFCC
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=SR,
            n_mfcc=N_MFCC,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        )

        # Shape: (13, 101)
        x = mfcc[np.newaxis, ..., np.newaxis]

        # Model output = P(UNKNOWN)
        p_unknown = float(model.predict(x, verbose=0)[0][0])

        # Therefore
        p_yes = 1.0 - p_unknown

        results.append(
            (p_yes, filepath)
        )

    except Exception as e:
        print(f"Error: {filepath}")
        print(e)

    if (i + 1) % 50 == 0:
        print(f"Processed {i + 1}/{len(audio_files)}")

# =========================
# SORT BY FALSE-YES SCORE
# =========================

results.sort(
    key=lambda x: x[0],
    reverse=True
)

# =========================
# PRINT TOP HARD NEGATIVES
# =========================

print("\n========== TRUE HARD NEGATIVES ==========")

for rank, (p_yes, filepath) in enumerate(results[:50], 1):

    print(
        f"{rank:02d} | "
        f"P(YES)={p_yes:.4f} | "
        f"{filepath}"
    )

# =========================
# SAVE RESULTS
# =========================

os.makedirs("dataset/hard_negatives", exist_ok=True)

with open(
    "dataset/hard_negatives/hard_negative_list.txt",
    "w"
) as f:

    for p_yes, filepath in results[:200]:

        f.write(
            f"{p_yes:.6f}\t{filepath}\n"
        )

print("\nSaved top 200 hard negatives to:")
print("dataset/hard_negatives/hard_negative_list.txt")