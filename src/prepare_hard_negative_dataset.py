import os
import random
import shutil

RAW = "dataset/raw"
BASE = "dataset/baseline0"
OUT = "dataset/baseline2"

random.seed(42)

HARD_WORDS = [
    "follow",
    "wow",
    "four",
    "bird",
    "down",
    "go",
    "nine",
    "on",
    "one",
    "off",
    "no",
    "dog"
]

HARD_TOTAL = 200


def wav_files(folder):
    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.endswith(".wav")
    ]


def copy_folder(source, destination):

    os.makedirs(destination, exist_ok=True)

    for filename in os.listdir(source):

        if filename.endswith(".wav"):

            shutil.copy2(
                os.path.join(source, filename),
                os.path.join(destination, filename)
            )


# Start by copying our existing Baseline 0 dataset
for split in ["train", "validation", "test"]:

    for label in ["yes", "unknown"]:

        source = os.path.join(
            BASE,
            split,
            label
        )

        destination = os.path.join(
            OUT,
            split,
            label
        )

        copy_folder(source, destination)


# Collect hard-negative candidates
candidates = []

for word in HARD_WORDS:

    folder = os.path.join(RAW, word)

    if not os.path.isdir(folder):
        continue

    candidates.extend(wav_files(folder))


random.shuffle(candidates)

# Add 200 hard negatives to TRAIN only
hard_samples = candidates[:HARD_TOTAL]

destination = os.path.join(
    OUT,
    "train",
    "unknown"
)

os.makedirs(destination, exist_ok=True)

for i, source in enumerate(hard_samples):

    filename = f"hard_{i:04d}.wav"

    shutil.copy2(
        source,
        os.path.join(destination, filename)
    )


print("Baseline 2 dataset prepared.")
print("Added hard negatives:", len(hard_samples))

print(
    "Training UNKNOWN total:",
    len(wav_files(os.path.join(OUT, "train", "unknown")))
)

print(
    "Validation UNKNOWN:",
    len(wav_files(os.path.join(OUT, "validation", "unknown")))
)

print(
    "Test UNKNOWN:",
    len(wav_files(os.path.join(OUT, "test", "unknown")))
)