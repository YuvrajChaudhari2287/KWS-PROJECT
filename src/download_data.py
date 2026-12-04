import tensorflow_datasets as tfds
import soundfile as sf
import numpy as np

# Load one example from Speech Commands
ds = tfds.load(
    "speech_commands",
    split="train",
    as_supervised=True
)

# Take the first audio sample
for audio, label in ds.take(1):
    audio = audio.numpy()

    print("Original shape:", audio.shape)
    print("Label:", label.numpy())

    # Speech Commands audio is already sampled at 16 kHz
    print("Sample rate: 16000 Hz")
    print("Duration:", len(audio) / 16000, "seconds")

    # Save it
    sf.write("test.wav", audio, 16000)

    print("Saved: test.wav")