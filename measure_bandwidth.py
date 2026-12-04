# ==========================================
# BANDWIDTH SAVINGS ESTIMATE
# ==========================================

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2       # 16-bit PCM
CHANNELS = 1

STREAM_DURATION = 30       # seconds
COMMAND_DURATION = 5       # seconds

# Continuous streaming
always_streaming = (
    SAMPLE_RATE
    * BYTES_PER_SAMPLE
    * CHANNELS
    * STREAM_DURATION
)

# Event-driven streaming
wake_triggered = (
    SAMPLE_RATE
    * BYTES_PER_SAMPLE
    * CHANNELS
    * COMMAND_DURATION
)

saved = always_streaming - wake_triggered
reduction = (saved / always_streaming) * 100

print("=" * 60)
print("        EDGE-TO-CLOUD BANDWIDTH ANALYSIS")
print("=" * 60)

print(f"Stream duration:       {STREAM_DURATION} seconds")
print(f"Command duration:      {COMMAND_DURATION} seconds")
print()

print(
    f"Always-streaming:      "
    f"{always_streaming:,} bytes "
    f"({always_streaming / 1024:.2f} KiB)"
)

print(
    f"Wake-triggered:        "
    f"{wake_triggered:,} bytes "
    f"({wake_triggered / 1024:.2f} KiB)"
)

print(
    f"Data saved:            "
    f"{saved:,} bytes "
    f"({saved / 1024:.2f} KiB)"
)

print(
    f"Bandwidth reduction:   "
    f"{reduction:.2f}%"
)

print("=" * 60)