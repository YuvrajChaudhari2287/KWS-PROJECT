import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================

AUDIO_FILE = "dataset/raw/yes/004ae714_nohash_0.wav"

OUTPUT_DIR = "plots"

SR = 16000

# Create output folder
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# LOAD AUDIO
# ==========================================

audio, sr = librosa.load(
    AUDIO_FILE,
    sr=SR,
    mono=True
)

print("Audio loaded successfully")
print("File:", AUDIO_FILE)
print("Sample rate:", sr)
print("Samples:", len(audio))
print("Duration:", len(audio) / sr, "seconds")


# ==========================================
# 1. SPEECH WAVEFORM
# ==========================================

plt.figure(figsize=(10, 4))

librosa.display.waveshow(
    audio,
    sr=sr
)

plt.title("Speech Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.tight_layout()

waveform_path = os.path.join(
    OUTPUT_DIR,
    "speech_waveform.png"
)

plt.savefig(
    waveform_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Saved:", waveform_path)


from config import N_MELS, N_FFT, HOP_LENGTH

# ==========================================
# 2. LOG-MEL SPECTROGRAM (128 mels, ~201 frames)
# ==========================================

mel = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS
)

log_mel = librosa.power_to_db(
    mel,
    ref=np.max
)

plt.figure(figsize=(10, 4))

librosa.display.specshow(
    log_mel,
    sr=sr,
    hop_length=HOP_LENGTH,
    x_axis="time",
    y_axis="mel"
)

plt.colorbar(
    format="%+2.0f dB"
)

plt.title("Log-Mel Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Mel Frequency")

plt.tight_layout()

logmel_path = os.path.join(
    OUTPUT_DIR,
    "log_mel_spectrogram.png"
)

plt.savefig(
    logmel_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Saved:", logmel_path)


# ==========================================
# 3. MFCC
# ==========================================

mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sr,
    n_mfcc=13,
    n_fft=512,
    hop_length=160
)

plt.figure(figsize=(10, 4))

librosa.display.specshow(
    mfcc,
    sr=sr,
    hop_length=160,
    x_axis="time"
)

plt.colorbar()

plt.title("MFCC Features")
plt.xlabel("Time (seconds)")
plt.ylabel("MFCC Coefficient")

plt.tight_layout()

mfcc_path = os.path.join(
    OUTPUT_DIR,
    "mfcc.png"
)

plt.savefig(
    mfcc_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Saved:", mfcc_path)


# ==========================================
# DONE
# ==========================================

print()
print("=" * 45)
print("ALL FEATURES GENERATED")
print("=" * 45)
print("Waveform :", waveform_path)
print("Log-Mel   :", logmel_path)
print("MFCC      :", mfcc_path)