import os
import random
import glob
import numpy as np
import soundfile as sf
import scipy.signal
import librosa

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_NOVA_DIR = os.path.join(PROJECT_DIR, "dataset", "raw", "nova")
NOISE_DIR = os.path.join(PROJECT_DIR, "dataset", "raw", "_background_noise_")
NUM_SAMPLES = 1000
SAMPLE_RATE = 16000
WINDOW_SAMPLES = 16000  # 1 second

os.makedirs(RAW_NOVA_DIR, exist_ok=True)
random.seed(42)
np.random.seed(42)

print("Step 1: Loading base 'nova' voice files...")
base_files = glob.glob(os.path.join(PROJECT_DIR, "base_nova_*.wav"))
if not base_files:
    raise RuntimeError("No base_nova_*.wav files found!")

base_utterances = []
for bf in base_files:
    y, sr = librosa.load(bf, sr=SAMPLE_RATE, mono=True)
    base_utterances.append(y)

print(f"Loaded {len(base_utterances)} base voice files.")

# Load background noise files if available
noise_buffers = []
if os.path.exists(NOISE_DIR):
    for f in os.listdir(NOISE_DIR):
        if f.endswith(".wav"):
            n_path = os.path.join(NOISE_DIR, f)
            try:
                n_audio, _ = librosa.load(n_path, sr=SAMPLE_RATE, mono=True)
                noise_buffers.append(n_audio)
            except Exception:
                pass

print(f"Loaded {len(noise_buffers)} background noise files.")
print(f"Step 2: Generating {NUM_SAMPLES} augmented 1-second 16kHz MONO WAV files...")

for i in range(NUM_SAMPLES):
    base = random.choice(base_utterances).copy()
    
    # Fast pitch & speed variation via resampling
    speed_factor = random.uniform(0.75, 1.35)
    target_length = max(100, int(len(base) / speed_factor))
    augmented = scipy.signal.resample(base, target_length)
    
    # Fit inside 1-second window
    if len(augmented) > WINDOW_SAMPLES:
        augmented = augmented[:WINDOW_SAMPLES]
    
    out_buffer = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    max_offset = max(0, WINDOW_SAMPLES - len(augmented))
    offset = random.randint(0, max_offset) if max_offset > 0 else 0
    out_buffer[offset:offset + len(augmented)] = augmented
    
    # Random volume scale
    out_buffer *= random.uniform(0.4, 1.0)
    
    # Add background noise (80% probability)
    if noise_buffers and random.random() < 0.8:
        noise = random.choice(noise_buffers)
        if len(noise) >= WINDOW_SAMPLES:
            start_idx = random.randint(0, len(noise) - WINDOW_SAMPLES)
            noise_clip = noise[start_idx:start_idx + WINDOW_SAMPLES].copy()
        else:
            noise_clip = np.pad(noise, (0, WINDOW_SAMPLES - len(noise)), mode='wrap')
        
        speech_power = np.mean(out_buffer ** 2) + 1e-8
        noise_power = np.mean(noise_clip ** 2) + 1e-8
        target_snr_db = random.uniform(5.0, 25.0)
        scale = np.sqrt(speech_power / (10 ** (target_snr_db / 10) * noise_power))
        out_buffer += noise_clip * scale
    
    # Normalize
    max_val = np.max(np.abs(out_buffer))
    if max_val > 0:
        out_buffer = (out_buffer / max_val) * random.uniform(0.6, 0.95)
    
    out_path = os.path.join(RAW_NOVA_DIR, f"{i:05d}.wav")
    sf.write(out_path, out_buffer.astype(np.float32), SAMPLE_RATE)

print(f"SUCCESS: Successfully generated {NUM_SAMPLES} samples in '{RAW_NOVA_DIR}'.")
