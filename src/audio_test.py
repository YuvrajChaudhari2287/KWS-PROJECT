import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

audio_path = "dataset/raw/yes/004ae714_nohash_0.wav"

# Load audio
audio, sr = librosa.load(
    audio_path,
    sr=16000,
    mono=True
)

print("Sample rate:", sr)
print("Number of samples:", len(audio))
print("Duration:", len(audio) / sr, "seconds")
print("Minimum amplitude:", np.min(audio))
print("Maximum amplitude:", np.max(audio))

# MFCC
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sr,
    n_mfcc=13,
    n_fft=512,
    hop_length=160
)

print("MFCC shape:", mfcc.shape)

# Plot waveform
plt.figure(figsize=(10, 4))
librosa.display.waveshow(audio, sr=sr)
plt.title("Speech Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()

# Plot MFCC
plt.figure(figsize=(10, 4))
librosa.display.specshow(
    mfcc,
    sr=sr,
    hop_length=160,
    x_axis="time"
)
plt.colorbar()
plt.title("MFCC Representation")
plt.xlabel("Time")
plt.ylabel("MFCC coefficient")
plt.tight_layout()
plt.show()