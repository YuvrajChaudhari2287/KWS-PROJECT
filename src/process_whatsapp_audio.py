import os
import glob
import random
import av
import numpy as np
import librosa
import soundfile as sf
import scipy.signal

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_DIR, "dataset", "raw")
RAW_NOVA_DIR = os.path.join(RAW_DIR, "nova")
PROCESSED_VOICES_DIR = os.path.join(PROJECT_DIR, "dataset", "raw_whatsapp_processed")
NOISE_DIR = os.path.join(RAW_DIR, "_background_noise_")

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 16000  # 1.0 second
NUM_AUGMENTED_SAMPLES = 1000

os.makedirs(PROCESSED_VOICES_DIR, exist_ok=True)
os.makedirs(RAW_NOVA_DIR, exist_ok=True)

random.seed(42)
np.random.seed(42)

def extract_audio_from_container(file_path):
    """Decode any audio/video container (.aac, .mp4, .opus, .ogg, .m4a) to mono float32 at 16kHz."""
    with av.open(file_path) as container:
        if len(container.streams.audio) == 0:
            return None
        stream = container.streams.audio[0]
        orig_sr = stream.rate
        frames = []
        for frame in container.decode(audio=0):
            frames.append(frame.to_ndarray())
        if not frames:
            return None
        
        audio = np.concatenate(frames, axis=1)
        # Mixdown to mono
        if audio.shape[0] > 1:
            audio = np.mean(audio, axis=0)
        else:
            audio = audio[0]
            
        if np.issubdtype(audio.dtype, np.integer):
            audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
        else:
            audio = audio.astype(np.float32)
            
        # Resample to 16 kHz
        if orig_sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=SAMPLE_RATE)
            
        return audio

def main():
    print("=" * 60)
    print("   CONVERTING WHATSAPP AUDIO FILES & BUILDING 'NOVA' DATASET")
    print("=" * 60)

    # 1. Find all WhatsApp files
    patterns = [
        os.path.join(RAW_DIR, "WhatsApp*.*"),
        os.path.join(RAW_DIR, "*.aac"),
        os.path.join(RAW_DIR, "*.mp4"),
        os.path.join(RAW_DIR, "*.opus"),
        os.path.join(RAW_DIR, "*.ogg"),
        os.path.join(RAW_DIR, "*.m4a"),
    ]
    raw_files = []
    for p in patterns:
        raw_files.extend(glob.glob(p))
    raw_files = sorted(list(set(raw_files)))

    print(f"Found {len(raw_files)} WhatsApp audio clips in {RAW_DIR}:")
    base_utterances = []

    for idx, f in enumerate(raw_files):
        fname = os.path.basename(f)
        try:
            audio = extract_audio_from_container(f)
            if audio is None or len(audio) == 0:
                print(f"  [{idx+1}] {fname} -> Empty audio stream, skipped.")
                continue

            # Trim leading/trailing silence (top_db=22)
            trimmed, _ = librosa.effects.trim(audio, top_db=22)
            
            # If the trimmed speech is too short (< 0.25s), keep original
            if len(trimmed) < int(SAMPLE_RATE * 0.25):
                trimmed = audio

            # Normalize peak volume
            peak = np.max(np.abs(trimmed))
            if peak > 0:
                trimmed = trimmed / peak * 0.95

            # Save clean reference WAV
            out_name = f"whatsapp_nova_{idx:02d}.wav"
            out_path = os.path.join(PROCESSED_VOICES_DIR, out_name)
            sf.write(out_path, trimmed, SAMPLE_RATE)

            base_utterances.append(trimmed)
            print(f"  [{idx+1}] {fname} -> Converted! (Duration: {len(trimmed)/SAMPLE_RATE:.2f}s, Peak: {peak:.2f})")
        except Exception as e:
            print(f"  [{idx+1}] {fname} -> Error decoding: {e}")

    if not base_utterances:
        raise RuntimeError("No valid WhatsApp voice recordings could be extracted!")

    print(f"\nSuccessfully extracted {len(base_utterances)} clean 'nova' speech samples.")

    # 2. Load background noise for realistic augmentation
    noise_buffers = []
    if os.path.exists(NOISE_DIR):
        for nf in os.listdir(NOISE_DIR):
            if nf.endswith(".wav"):
                n_path = os.path.join(NOISE_DIR, nf)
                try:
                    n_audio, _ = librosa.load(n_path, sr=SAMPLE_RATE, mono=True)
                    noise_buffers.append(n_audio)
                except Exception:
                    pass
    print(f"Loaded {len(noise_buffers)} background noise profiles for acoustic augmentation.")

    # 3. Generate 1,000 augmented 1-second WAV files for training
    print(f"\nSynthesizing {NUM_AUGMENTED_SAMPLES} augmented 1-second 16kHz WAV files in '{RAW_NOVA_DIR}'...")
    
    # Clear out old synthetic files in raw/nova
    for old_f in glob.glob(os.path.join(RAW_NOVA_DIR, "*.wav")):
        try:
            os.remove(old_f)
        except Exception:
            pass

    for i in range(NUM_AUGMENTED_SAMPLES):
        base = random.choice(base_utterances).copy()

        # Augmentation 1: Speed / Pitch variation (0.80x to 1.25x)
        speed_factor = random.uniform(0.80, 1.25)
        target_len = max(500, int(len(base) / speed_factor))
        augmented = scipy.signal.resample(base, target_len)

        # Truncate if longer than 1 second
        if len(augmented) > WINDOW_SAMPLES:
            augmented = augmented[:WINDOW_SAMPLES]

        # Augmentation 2: Random time alignment inside 1.0 second window
        out_buf = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        max_shift = max(0, WINDOW_SAMPLES - len(augmented))
        shift = random.randint(0, max_shift) if max_shift > 0 else 0
        out_buf[shift:shift + len(augmented)] = augmented

        # Augmentation 3: Random volume gain (0.4 to 1.0)
        out_buf *= random.uniform(0.40, 1.0)

        # Augmentation 4: Mix background noise (80% probability) at 8 to 28 dB SNR
        if noise_buffers and random.random() < 0.80:
            noise = random.choice(noise_buffers)
            if len(noise) >= WINDOW_SAMPLES:
                s_idx = random.randint(0, len(noise) - WINDOW_SAMPLES)
                n_slice = noise[s_idx:s_idx + WINDOW_SAMPLES].copy()
            else:
                n_slice = np.pad(noise, (0, WINDOW_SAMPLES - len(noise)), mode="wrap")

            speech_pwr = np.mean(out_buf ** 2) + 1e-8
            noise_pwr = np.mean(n_slice ** 2) + 1e-8
            snr_db = random.uniform(8.0, 28.0)
            scale = np.sqrt(speech_pwr / (10 ** (snr_db / 10) * noise_pwr))
            out_buf += n_slice * scale

        # Peak normalization
        max_v = np.max(np.abs(out_buf))
        if max_v > 0:
            out_buf = (out_buf / max_v) * random.uniform(0.65, 0.95)

        out_path = os.path.join(RAW_NOVA_DIR, f"{i:05d}.wav")
        sf.write(out_path, out_buf.astype(np.float32), SAMPLE_RATE)

    print("=" * 60)
    print(f"SUCCESS: Generated {NUM_AUGMENTED_SAMPLES} training clips in '{RAW_NOVA_DIR}'")
    print("=" * 60)

if __name__ == "__main__":
    main()
