# =============================================================
# config.py  —  KWS Project Shared Configuration
# =============================================================
# All hyperparameters live here. Every script imports from
# this file. NEVER copy-paste these values into other files.
# =============================================================

# ── Audio ────────────────────────────────────────────────────
SAMPLE_RATE   = 16000        # Hz  (Google Speech Commands standard)
WINDOW_SAMPLES = 16000       # 1 second of audio = 16000 samples

# ── Feature extraction ────────────────────────────────────────
N_MELS        = 128          # Mel filter banks  (128 features)
N_FFT         = 1024         # FFT window size (provides 513 frequency bins for 128 mels)
HOP_LENGTH    = 80           # Hop size → 201 frames per 1-second window (a few hundred frames)
N_FRAMES      = 201          # Time frames per feature map  (floor(16000/80) + 1 = 201)

# ── Input shape fed to the CNN ───────────────────────────────
INPUT_SHAPE   = (N_MELS, N_FRAMES, 1)   # height × width × channels (128, 201, 1)

# ── Labels ───────────────────────────────────────────────────
# IMPORTANT: kept consistent across ALL scripts
# 0 = UNKNOWN   1 = NOVA
CLASS_NAMES   = ["unknown", "nova"]
LABEL_UNKNOWN = 0
LABEL_KEYWORD = 1
LABEL_YES     = 1

# ── Dataset paths ────────────────────────────────────────────
RAW_DIR                 = "dataset/raw"
BASELINE0_DIR           = "dataset/baseline0"
BASELINE2_DIR           = "dataset/baseline2"
BASELINE3_DIR           = "dataset/baseline3"

FEATURES_DIR            = "dataset/features"
LOGMEL_FEATURES_DIR     = "dataset/logmel_features"
BASELINE2_FEATURES_DIR  = "dataset/baseline2_features"
BASELINE3_FEATURES_DIR  = "dataset/features_baseline3"

HARD_NEGATIVES_DIR      = "dataset/hard_negatives"

# ── Model paths ──────────────────────────────────────────────
MODEL_BASELINE0         = "models_baseline0.keras"
MODEL_BASELINE1_LOGMEL  = "models_baseline1_logmel.keras"
MODEL_BASELINE2_HARDNEG = "models_baseline2_hardneg.keras"
MODEL_BASELINE3         = "models_baseline3.keras"
MODEL_DSCNN             = "models_dscnn.keras"
MODEL_DSCNN_INT8        = "models_dscnn_int8.tflite"

# ── Training ─────────────────────────────────────────────────
EPOCHS        = 20           # Increased from 15; EarlyStopping prevents overfit
BATCH_SIZE    = 32
LEARNING_RATE = 0.001        # Adam default

# ── Streaming / Inference ────────────────────────────────────
STREAM_HOP_SAMPLES = 4000   # 0.25 second hop between inference windows
THRESHOLD          = 0.5    # Default detection threshold
COOLDOWN_SEC       = 1.5    # Seconds to ignore after a detection

# ── Quantization ─────────────────────────────────────────────
CALIBRATION_SAMPLES = 500   # Samples used for INT8 post-training quantization

# ── Hard-negative mining ─────────────────────────────────────
HARD_NEGATIVE_DIRS = [
    "dataset/raw/no",
    "dataset/raw/zero",
    "dataset/raw/one",
    "dataset/raw/two",
    "dataset/raw/three",
    "dataset/raw/four",
    "dataset/raw/five",
    "dataset/raw/six",
    "dataset/raw/seven",
    "dataset/raw/eight",
    "dataset/raw/nine",
    "dataset/raw/follow",
    "dataset/raw/wow",
    "dataset/raw/bird",
    "dataset/raw/dog",
    "dataset/raw/go",
    "dataset/raw/on",
    "dataset/raw/off",
    "dataset/raw/down",
]

# ── Self-test (run: python config.py) ────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("KWS Project — Configuration")
    print("=" * 50)
    print(f"Sample rate:       {SAMPLE_RATE} Hz")
    print(f"Window:            {WINDOW_SAMPLES} samples ({WINDOW_SAMPLES/SAMPLE_RATE:.1f} s)")
    print(f"Mel bands:         {N_MELS}")
    print(f"FFT size:          {N_FFT}")
    print(f"Hop length:        {HOP_LENGTH}")
    print(f"Time frames:       {N_FRAMES}")
    print(f"Input shape:       {INPUT_SHAPE}")
    print(f"Epochs:            {EPOCHS}")
    print(f"Batch size:        {BATCH_SIZE}")
    print(f"Threshold:         {THRESHOLD}")
    print(f"Cooldown:          {COOLDOWN_SEC} s")
    print(f"Calibration samp.: {CALIBRATION_SAMPLES}")
    print("=" * 50)
    print("config.py OK")
