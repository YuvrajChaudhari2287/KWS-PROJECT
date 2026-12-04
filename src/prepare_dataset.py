import os
import random
import shutil

RAW = "dataset/raw"
OUT = "dataset/baseline0"

random.seed(42)

# Number of files
NUM_YES = 1000
NUM_UNKNOWN = 1000

# Get NOVA files
yes_files = [
    os.path.join(RAW, "nova", f)
    for f in os.listdir(os.path.join(RAW, "nova"))
    if f.endswith(".wav")
]

# Get UNKNOWN files from all other word folders
unknown_files = []

for folder in os.listdir(RAW):
    folder_path = os.path.join(RAW, folder)

    if folder == "nova" or folder == "_background_noise_":
        continue

    if not os.path.isdir(folder_path):
        continue

    for f in os.listdir(folder_path):
        if f.endswith(".wav"):
            unknown_files.append(
                os.path.join(folder_path, f)
            )

random.shuffle(yes_files)
random.shuffle(unknown_files)

yes_files = yes_files[:NUM_YES]
unknown_files = unknown_files[:NUM_UNKNOWN]


def split_files(files):
    train_end = int(0.8 * len(files))
    val_end = int(0.9 * len(files))

    return (
        files[:train_end],
        files[train_end:val_end],
        files[val_end:]
    )


yes_train, yes_val, yes_test = split_files(yes_files)
unk_train, unk_val, unk_test = split_files(unknown_files)


def copy_files(files, destination):
    os.makedirs(destination, exist_ok=True)

    for i, source in enumerate(files):
        filename = f"{i:05d}.wav"
        shutil.copy2(source, os.path.join(destination, filename))


copy_files(yes_train, f"{OUT}/train/nova")
copy_files(yes_val, f"{OUT}/validation/nova")
copy_files(yes_test, f"{OUT}/test/nova")

copy_files(unk_train, f"{OUT}/train/unknown")
copy_files(unk_val, f"{OUT}/validation/unknown")
copy_files(unk_test, f"{OUT}/test/unknown")

print("Dataset prepared.")
print("NOVA:")
print("  Train:", len(yes_train))
print("  Validation:", len(yes_val))
print("  Test:", len(yes_test))

print("UNKNOWN:")
print("  Train:", len(unk_train))
print("  Validation:", len(unk_val))
print("  Test:", len(unk_test))