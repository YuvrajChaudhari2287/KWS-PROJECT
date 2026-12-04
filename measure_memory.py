# ==========================================
# KWS MEMORY BUDGET
# ==========================================

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2       # PCM16
CHANNELS = 1

# 1 second of microphone audio
audio_buffer = SAMPLE_RATE * BYTES_PER_SAMPLE * CHANNELS

# MFCC tensor
MFCC_COEFFS = 13
FRAMES = 101
BYTES_PER_MFCC = 1         # INT8

feature_buffer = (
    MFCC_COEFFS
    * FRAMES
    * BYTES_PER_MFCC
)

# Pre-roll audio: 0.5 second
PRE_ROLL_SECONDS = 0.5

pre_roll = int(
    SAMPLE_RATE
    * PRE_ROLL_SECONDS
    * BYTES_PER_SAMPLE
)

MODEL_BYTES = 12240

print("=" * 60)
print("             KWS MEMORY BUDGET")
print("=" * 60)

print(
    f"1-second PCM audio:       "
    f"{audio_buffer:,} bytes "
    f"({audio_buffer / 1024:.2f} KiB)"
)

print(
    f"INT8 MFCC tensor:          "
    f"{feature_buffer:,} bytes "
    f"({feature_buffer / 1024:.2f} KiB)"
)

print(
    f"0.5-second pre-roll:       "
    f"{pre_roll:,} bytes "
    f"({pre_roll / 1024:.2f} KiB)"
)

print(
    f"INT8 model file:           "
    f"{MODEL_BYTES:,} bytes "
    f"({MODEL_BYTES / 1024:.2f} KiB)"
)

total = (
    audio_buffer
    + feature_buffer
    + pre_roll
    + MODEL_BYTES
)

print()
print(
    f"Basic total:               "
    f"{total:,} bytes "
    f"({total / 1024:.2f} KiB)"
)

print()
print("NOTE: This is NOT the final MCU RAM usage.")
print("Tensor arena, stack, firmware buffers and")
print("runtime overhead must be measured on STM32.")
print("=" * 60)