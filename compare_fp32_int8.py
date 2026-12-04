import numpy as np
import librosa
import tensorflow as tf

# =========================
# CONFIG
# =========================

SR = 16000
WINDOW = 16000

FP32_MODEL = "models_dscnn.keras"
INT8_MODEL = "models_dscnn_int8.tflite"

# Use one YES and one negative file
YES_FILE = "dataset/raw/yes/0a7c2a8d_nohash_0.wav"
NEG_FILE = "dataset/raw/no/012c8314_nohash_0.wav"

# =========================
# FEATURE EXTRACTION
# =========================

def load_audio(path):

    audio, _ = librosa.load(
        path,
        sr=SR,
        mono=True
    )

    if len(audio) < WINDOW:
        audio = np.pad(
            audio,
            (0, WINDOW - len(audio))
        )
    else:
        audio = audio[:WINDOW]

    return audio.astype(np.float32)


def extract_features(audio):

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SR,
        n_fft=512,
        hop_length=160,
        n_mels=13
    )

    log_mel = librosa.power_to_db(mel)

    log_mel = log_mel[:, :101]

    if log_mel.shape[1] < 101:

        pad = 101 - log_mel.shape[1]

        log_mel = np.pad(
            log_mel,
            ((0, 0), (0, pad)),
            mode="constant"
        )

    return log_mel.astype(
        np.float32
    )[..., np.newaxis]


# =========================
# LOAD FP32
# =========================

print("Loading FP32 model...")

fp32_model = tf.keras.models.load_model(
    FP32_MODEL
)

print("FP32 loaded.")


# =========================
# LOAD INT8
# =========================

print("Loading INT8 model...")

interpreter = tf.lite.Interpreter(
    model_path=INT8_MODEL
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_index = input_details[0]["index"]
output_index = output_details[0]["index"]

input_scale, input_zero = (
    input_details[0]["quantization"]
)

output_scale, output_zero = (
    output_details[0]["quantization"]
)

print("INT8 loaded.")

print(
    "Input quantization:",
    input_scale,
    input_zero
)

print(
    "Output quantization:",
    output_scale,
    output_zero
)


# =========================
# PREDICTION FUNCTIONS
# =========================

def fp32_predict(audio):

    features = extract_features(audio)

    features = np.expand_dims(
        features,
        axis=0
    )

    prediction = fp32_model.predict(
        features,
        verbose=0
    )

    return float(prediction[0][0])


def int8_predict(audio):

    features = extract_features(audio)

    features = np.expand_dims(
        features,
        axis=0
    )

    input_int8 = np.round(
        features / input_scale
        + input_zero
    )

    input_int8 = np.clip(
        input_int8,
        -128,
        127
    ).astype(np.int8)

    interpreter.set_tensor(
        input_index,
        input_int8
    )

    interpreter.invoke()

    output_int8 = interpreter.get_tensor(
        output_index
    )

    output = (
        output_int8.astype(np.float32)
        - output_zero
    ) * output_scale

    return float(output[0][0])


# =========================
# TEST
# =========================

print()
print("=" * 60)
print("       FP32 vs INT8 COMPARISON")
print("=" * 60)

for name, path in [
    ("YES", YES_FILE),
    ("NEGATIVE", NEG_FILE)
]:

    print()
    print("Testing:", name)
    print("File:", path)

    audio = load_audio(path)

    fp32 = fp32_predict(audio)
    int8 = int8_predict(audio)

    print(
        f"FP32 probability: {fp32:.6f}"
    )

    print(
        f"INT8 probability: {int8:.6f}"
    )

    print(
        f"Difference:       {abs(fp32-int8):.6f}"
    )