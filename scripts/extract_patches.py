# scripts/extract_patches.py
import os, glob, cv2, numpy as np

BASE = r"C:\Users\ashut\major_project1"

CROPPED_COLOR_ROOT = os.path.join(BASE, "processed", "cropped_color")
CROPPED_BIN_ROOT   = os.path.join(BASE, "processed", "bin_full")
OUT = os.path.join(BASE, "processed", "dataset")

PATCH = 256
STRIDE = 256
INK_THRESHOLD = 0.02  # keep patches with 2% or more ink

# Create output folders
for p in ["train/input", "train/target", "test/input", "test/target"]:
    os.makedirs(os.path.join(OUT, p), exist_ok=True)

# Counters
total_train = 0
total_test = 0

def extract_for_pair(cpath, bpath, out_input, out_target, is_train):
    global total_train, total_test

    cimg = cv2.imdecode(np.fromfile(cpath, dtype=np.uint8), cv2.IMREAD_COLOR)
    bimg = cv2.imdecode(np.fromfile(bpath, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

    H, W = bimg.shape[:2]
    idx = 0

    for y in range(0, H - PATCH + 1, STRIDE):
        for x in range(0, W - PATCH + 1, STRIDE):

            pb = bimg[y:y+PATCH, x:x+PATCH]
            ink = np.count_nonzero(pb > 128)

            # skip blank patches
            if ink < INK_THRESHOLD * PATCH * PATCH:
                idx += 1
                continue

            pc = cimg[y:y+PATCH, x:x+PATCH]

            fname = f"{os.path.splitext(os.path.basename(cpath))[0]}_p{idx:04d}.png"

            pb3 = cv2.cvtColor(pb, cv2.COLOR_GRAY2BGR)

            cv2.imencode(".png", pb3)[1].tofile(os.path.join(out_input, fname))
            cv2.imencode(".png", pc)[1].tofile(os.path.join(out_target, fname))

            if is_train:
                total_train += 1
            else:
                total_test += 1

            idx += 1


print("Extracting patches...")

persons = sorted([d for d in glob.glob(os.path.join(CROPPED_COLOR_ROOT, "*")) if os.path.isdir(d)])

for person in persons:
    pname = os.path.basename(person)

    # locate color + bin folders
    cpaths = sorted(glob.glob(os.path.join(CROPPED_COLOR_ROOT, pname, "*")))
    bpaths = sorted(glob.glob(os.path.join(CROPPED_BIN_ROOT, pname, "*")))

    if len(cpaths) < 4 or len(bpaths) < 4:
        print(f"[WARNING] Skipping {pname} — less than 4 pages.")
        continue

    # First 2 pages → train
    train_pairs = list(zip(cpaths[:2], bpaths[:2]))

    # Last 2 pages → test
    test_pairs  = list(zip(cpaths[2:4], bpaths[2:4]))

    print(f"Processing {pname} — train pages: {train_pairs}, test pages: {test_pairs}")

    # TRAIN PATCHES
    for cpath, bpath in train_pairs:
        extract_for_pair(
            cpath, bpath,
            os.path.join(OUT, "train", "input"),
            os.path.join(OUT, "train", "target"),
            is_train=True
        )

    # TEST PATCHES
    for cpath, bpath in test_pairs:
        extract_for_pair(
            cpath, bpath,
            os.path.join(OUT, "test", "input"),
            os.path.join(OUT, "test", "target"),
            is_train=False
        )

print("Done!")
print("Train patches:", total_train)
print("Test patches :", total_test)

