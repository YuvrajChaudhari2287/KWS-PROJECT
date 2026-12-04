import os
import sys
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import BASELINE0_DIR, BASELINE3_DIR, CLASS_NAMES

BASELINE0 = BASELINE0_DIR
BASELINE3 = BASELINE3_DIR

HARD_NEG_FILE = "dataset/hard_negatives/hard_negative_list.txt"

# Clean destination
if os.path.exists(BASELINE3):
    shutil.rmtree(BASELINE3)

# Create directories
for split in ["train", "validation", "test"]:
    for label in CLASS_NAMES:
        os.makedirs(
            os.path.join(BASELINE3, split, label),
            exist_ok=True
        )

# Copy Baseline 0 dataset
print("Copying Baseline 0 dataset (nova + unknown)...")

for split in ["train", "validation", "test"]:
    for label in CLASS_NAMES:

        src = os.path.join(BASELINE0, split, label)
        dst = os.path.join(BASELINE3, split, label)

        if os.path.exists(src):
            for file in os.listdir(src):
                shutil.copy2(
                    os.path.join(src, file),
                    os.path.join(dst, file)
                )

# Read hard-negative list
print("Reading hard negatives...")

with open(HARD_NEG_FILE, "r") as f:
    lines = f.readlines()

# Take top 200
hard_negatives = lines[:200]

count = 0

for line in hard_negatives:

    parts = line.strip().split("\t")

    if len(parts) != 2:
        continue

    score = float(parts[0])
    source = parts[1]

    filename = os.path.basename(source)

    # Give each file a unique name
    filename = f"hard_{count:03d}_{filename}"

    destination = os.path.join(
        BASELINE3,
        "train",
        "unknown",
        filename
    )

    shutil.copy2(source, destination)

    count += 1

print()
print("========== BASELINE 3 DATASET ==========")
print(f"Hard negatives added: {count}")
print()
print("Dataset location:")
print(BASELINE3)