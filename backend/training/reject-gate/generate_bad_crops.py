"""
Generates synthetic "bad crop" training data for the reject gate (Stage
3a) from real good crops, using the corruption types in corruptions.py
(gaussian_blur, motion_blur, jpeg, downscale).

Every good crop gets exactly ONE corrupted version -- one filter, chosen
at random per image, at a random severity within that filter's calibrated
range (see calibrate_corruption.py: severity ranges are picked from how
much each filter actually shifts the DINOv3 embedding, not a guessed
percentage). This runs over ALL crops in GOOD_CROPS_DIR, not a sample.

Writes into /home/ans.shahzad@vaival.tech/Downloads/bad_crops, alongside
the real, manually-reviewed bad crops already there. Replaces only the
previously-generated synthetic files (identifiable by their
`__{filter}.jpg` suffix); the real crops are never touched.

Run directly (from backend/):
    ./.venv/bin/python "training/reject-gate/generate_bad_crops.py"
"""

import os
import random
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corruptions import CORRUPTIONS  # noqa: E402

GOOD_CROPS_DIR = "/home/ans.shahzad@vaival.tech/Downloads/good_crops"
OUT_DIR = "/home/ans.shahzad@vaival.tech/Downloads/bad_crops"

SEED = 42

# Severity range per type, picked from calibrate_corruption.py's measured
# embedding shift -- jpeg barely moves the embedding at low severity, so
# it's skewed toward its high end; the others separate cleanly across a
# wider range.
SEVERITY_RANGES = {
    "gaussian_blur": (0.3, 0.9),
    "motion_blur": (0.3, 0.9),
    "downscale": (0.3, 0.9),
    "jpeg": (0.6, 1.0),
}

SUFFIXES = tuple(f"__{name}.jpg" for name in CORRUPTIONS)


def main():
    all_files = [f for f in os.listdir(OUT_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    previous_synthetic = [f for f in all_files if f.endswith(SUFFIXES) or "__" in f]
    real = [f for f in all_files if f not in previous_synthetic]

    for f in previous_synthetic:
        os.remove(os.path.join(OUT_DIR, f))
    print(f"Removed {len(previous_synthetic)} previously-generated synthetic crops "
          f"(kept {len(real)} real crops untouched)", flush=True)

    good_files = sorted(
        f for f in os.listdir(GOOD_CROPS_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    print(f"Generating from all {len(good_files)} crops in {GOOD_CROPS_DIR}", flush=True)

    rng = random.Random(SEED)
    filter_names = list(CORRUPTIONS.keys())
    generated = 0
    for fname in good_files:
        path = os.path.join(GOOD_CROPS_DIR, fname)
        img = Image.open(path).convert("RGB")
        source_stem = os.path.splitext(fname)[0]

        corruption_name = rng.choice(filter_names)
        fn = CORRUPTIONS[corruption_name]
        lo, hi = SEVERITY_RANGES[corruption_name]
        severity = rng.uniform(lo, hi)
        corrupted = fn(img, severity)

        out_name = f"{source_stem}__{corruption_name}.jpg"
        corrupted.save(os.path.join(OUT_DIR, out_name), format="JPEG", quality=95)
        generated += 1

    total = len(real) + generated
    print(f"Generated {generated} synthetic bad crops (one filter each, randomly chosen "
          f"from {filter_names})", flush=True)
    print(f"\nTotal bad crops in {OUT_DIR}: {total} ({len(real)} real + {generated} synthetic)")
    print(f"Train with: ./.venv/bin/python train_heads.py --skip-sku-head "
          f"--invalid-crops \"{OUT_DIR}\"")


if __name__ == "__main__":
    main()
