import numpy as np
import tensorflow as tf
import librosa


MODEL_PATH = "models_baseline0.keras"

SAMPLE_RATE = 16000
WINDOW_LENGTH = 16000
HOP_LENGTH = 8000       # 50% overlap

MFCC = 13
N_FFT = 512
MFCC_HOP = 160


model = tf.keras.models.load_model(MODEL_PATH)


def get_mfcc(audio):

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=MFCC,
        n_fft=N_FFT,
        hop_length=MFCC_HOP
    )

    return mfcc.astype(np.float32)


def predict_window(audio):

    # Force exactly one second
    if len(audio) < WINDOW_LENGTH:
        audio = np.pad(
            audio,
            (0, WINDOW_LENGTH - len(audio))
        )
    else:
        audio = audio[:WINDOW_LENGTH]

    features = get_mfcc(audio)

    features = features[np.newaxis, ..., np.newaxis]

    probability = model.predict(
        features,
        verbose=0
    )[0][0]

    return probability


def simulate_stream(path):

    audio, sr = librosa.load(
        path,
        sr=SAMPLE_RATE,
        mono=True
    )

    probabilities = []

    for start in range(
        0,
        len(audio) - WINDOW_LENGTH + 1,
        HOP_LENGTH
    ):

        window = audio[
            start:start + WINDOW_LENGTH
        ]

        p = predict_window(window)

        probabilities.append(p)

    return probabilities


# Test on one UNKNOWN recording
unknown_file = "dataset/baseline0/test/unknown/00000.wav"

probabilities = simulate_stream(unknown_file)

print("\nWindow probabilities:")

for i, p in enumerate(probabilities):

    print(
        f"Window {i}: {p:.3f}"
    )


# Temporal decision
threshold = 0.5

consecutive_required = 2

count = 0
trigger = False

for p in probabilities:

    if p >= threshold:

        count += 1

        if count >= consecutive_required:

            trigger = True

    else:

        count = 0


print("\n========== RESULT ==========")
print("Trigger:", trigger)