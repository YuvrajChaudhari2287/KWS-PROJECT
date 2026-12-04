# =============================================================
# features.py  —  KWS Project Shared Feature Extraction
# =============================================================
# Single definition of extract_features() used by EVERY script
# in the project (training, evaluation, streaming, benchmarks).
#
# Feature: Log-Mel Spectrogram
#   • 128 mel filter banks  (high spectral resolution: 128 features)
#   • 201 time frames       (covers exactly 1 second at HOP=80: a few hundred frames)
#   • Output: float32 array of shape (N_MELS, N_FRAMES) = (128, 201)
#
# NOTE: MFCC was used in earlier baselines but caused a critical
# mismatch — training used librosa.mfcc() while streaming used
# melspectrogram(). Log-mel is now standardised everywhere.
# =============================================================

import numpy as np
import librosa

# Import constants from shared config
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    N_MELS,
    N_FFT,
    HOP_LENGTH,
    N_FRAMES,
)


def load_audio(path: str) -> np.ndarray:
    """
    Load a WAV file, resample to SAMPLE_RATE, convert to mono,
    and force exactly WINDOW_SAMPLES samples (pad or truncate).

    Returns
    -------
    np.ndarray  shape (WINDOW_SAMPLES,)  dtype float32
    """
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)

    if len(audio) < WINDOW_SAMPLES:
        audio = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
    else:
        audio = audio[:WINDOW_SAMPLES]

    return audio.astype(np.float32)


def extract_features(audio: np.ndarray) -> np.ndarray:
    """
    Compute a Log-Mel Spectrogram from a 1-second audio clip.

    Parameters
    ----------
    audio : np.ndarray  shape (WINDOW_SAMPLES,)  dtype float32
        Raw 16 kHz mono audio, exactly 1 second long.

    Returns
    -------
    np.ndarray  shape (N_MELS, N_FRAMES)  dtype float32
        Log-mel spectrogram suitable for CNN input.
        Add a channel dimension before feeding to the model:
            features[..., np.newaxis]  → (N_MELS, N_FRAMES, 1)
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )

    # Convert power to dB (log scale), referenced to fixed level (1.0)
    log_mel = librosa.power_to_db(mel, ref=1.0)

    # Normalize log_mel to approx range [0, 1] for stable CNN training
    log_mel = (log_mel + 80.0) / 80.0
    log_mel = np.clip(log_mel, 0.0, 1.0)

    # Ensure exactly N_FRAMES columns (should already be correct for
    # exactly WINDOW_SAMPLES input, but guards against edge cases)
    if log_mel.shape[1] > N_FRAMES:
        log_mel = log_mel[:, :N_FRAMES]
    elif log_mel.shape[1] < N_FRAMES:
        pad = N_FRAMES - log_mel.shape[1]
        log_mel = np.pad(log_mel, ((0, 0), (0, pad)), mode="constant")

    return log_mel.astype(np.float32)


def extract_features_from_file(path: str) -> np.ndarray:
    """
    Convenience wrapper: load audio from file and extract features.

    Returns
    -------
    np.ndarray  shape (N_MELS, N_FRAMES)  dtype float32
    """
    audio = load_audio(path)
    return extract_features(audio)


# ── Self-test (run: python features.py) ──────────────────────
if __name__ == "__main__":
    import tempfile
    import soundfile as sf

    print("=" * 50)
    print("features.py — self-test")
    print("=" * 50)

    # Generate 1 second of silence
    silence = np.zeros(WINDOW_SAMPLES, dtype=np.float32)

    feats = extract_features(silence)

    print(f"Input audio shape:   {silence.shape}")
    print(f"Output feature shape: {feats.shape}")
    print(f"Expected shape:       ({N_MELS}, {N_FRAMES})")

    assert feats.shape == (N_MELS, N_FRAMES), (
        f"Shape mismatch! Got {feats.shape}, expected ({N_MELS}, {N_FRAMES})"
    )

    print(f"Feature dtype:        {feats.dtype}")
    print(f"Feature min/max:      {feats.min():.2f} / {feats.max():.2f}")
    print("=" * 50)
    print("features.py OK")
