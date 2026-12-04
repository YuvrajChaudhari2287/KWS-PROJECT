import os
import numpy as np
import librosa
import tensorflow as tf

MODEL_PATH = "models_baseline0.keras"

SAMPLE_RATE = 16000
WINDOW = 16000          # 1 second
STEP = 8000             # 500 ms

N_MFCC = 13
N_FFT = 512
MFCC_HOP = 160

model = tf.keras.models.load_model(MODEL_PATH)


def extract_mfcc(audio):

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=MFCC_HOP
    )

    return mfcc.astype(np.float32)


def predict_window(audio):

    if len(audio) < WINDOW:
        audio = np.pad(
            audio,
            (0, WINDOW - len(audio))
        )

    features = extract_mfcc(audio)

    features = features[np.newaxis, ..., np.newaxis]

    probability = model.predict(
        features,
        verbose=0
    )[0][0]

    return probability


def create_stream(files):

    audio_parts = []

    for path in files:

        audio, sr = librosa.load(
            path,
            sr=SAMPLE_RATE,
            mono=True
        )

        audio_parts.append(audio)

    return np.concatenate(audio_parts)


def run_stream(audio):

    probabilities = []

    for start in range(
        0,
        len(audio) - WINDOW + 1,
        STEP
    ):

        window = audio[
            start:start + WINDOW
        ]

        p = predict_window(window)

        probabilities.append(p)

    return probabilities


# ------------------------------------------------
# Build a stream from UNKNOWN recordings
# ------------------------------------------------

unknown_folder = "dataset/raw/no"

files = [
    os.path.join(unknown_folder, f)
    for f in os.listdir(unknown_folder)
    if f.endswith(".wav")
]

# Use first 10 recordings
files = files[:10]

print("Using", len(files), "unknown recordings.")

stream = create_stream(files)

print("Stream duration:",
      len(stream) / SAMPLE_RATE,
      "seconds")


# ------------------------------------------------
# Run CNN over continuous stream
# ------------------------------------------------

probabilities = run_stream(stream)

print("\n========== STREAM PREDICTIONS ==========")

for i, p in enumerate(probabilities):

    time = i * STEP / SAMPLE_RATE

    print(
        f"{time:5.2f}s : {p:.3f}"
    )


# ------------------------------------------------
# Compare two trigger strategies
# ------------------------------------------------

threshold = 0.5


# Strategy A:
# One detection = trigger

trigger_a = False

for p in probabilities:

    if p >= threshold:

        trigger_a = True
        break


# Strategy B:
# Two consecutive detections = trigger

trigger_b = False
count = 0

for p in probabilities:

    if p >= threshold:

        count += 1

        if count >= 2:

            trigger_b = True
            break

    else:

        count = 0


print("\n========== TEMPORAL TEST ==========")

print(
    "Single detection trigger:",
    trigger_a
)

print(
    "Two consecutive detections:",
    trigger_b
)