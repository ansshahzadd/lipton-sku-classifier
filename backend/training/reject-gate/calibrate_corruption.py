"""
Calibrates corruption severity against what actually matters: how much it
shifts the DINOv3 embedding the reject gate is trained on. A "50% blur" in
PIL terms can be nearly invisible to a robust feature extractor -- this
measures the real effect instead of assuming the percentage means anything.

For each corruption type, applies severities 0.2/0.4/0.6/0.8/1.0 to a
sample of real good crops and reports the mean cosine similarity between
the original and corrupted embeddings. Lower similarity = bigger shift.
Target: land somewhere that's clearly separable from "barely touched"
(similarity near 1.0) without being absurdly destroyed (similarity near 0,
unlike anything a real degraded photo looks like).

Run directly (from backend/):
    ./.venv/bin/python "training/reject-gate/calibrate_corruption.py"
"""

import os
import random
import sys

import numpy as np
from PIL import Image

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pipeline  # noqa: E402
from corruptions import CORRUPTIONS  # noqa: E402

GOOD_CROPS_DIR = "/home/ans.shahzad@vaival.tech/Downloads/chup krbe kuttay/dataset"
N_SAMPLES = 10
SEVERITIES = (0.2, 0.4, 0.6, 0.8, 1.0)
SEED = 42


def sample_good_crops(n, seed):
    class_dirs = [
        d for d in os.listdir(GOOD_CROPS_DIR)
        if os.path.isdir(os.path.join(GOOD_CROPS_DIR, d)) and not d.startswith("_")
    ]
    rng = random.Random(seed)
    rng.shuffle(class_dirs)
    paths = []
    for cls in class_dirs:
        files = [f for f in os.listdir(os.path.join(GOOD_CROPS_DIR, cls))
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if files:
            paths.append(os.path.join(GOOD_CROPS_DIR, cls, rng.choice(files)))
        if len(paths) >= n:
            break
    return paths


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    paths = sample_good_crops(N_SAMPLES, SEED)
    print(f"Sampled {len(paths)} good crops across different classes\n", flush=True)

    processor, model = pipeline.load_dinov3_model()

    originals = [Image.open(p).convert("RGB") for p in paths]
    orig_embeds = [pipeline.embed_crop(img, processor, model) for img in originals]

    print(f"{'corruption':<16}", end="")
    for s in SEVERITIES:
        print(f"sev={s:<10.1f}", end="")
    print()
    print("-" * (16 + 14 * len(SEVERITIES)))

    for name, fn in CORRUPTIONS.items():
        print(f"{name:<16}", end="", flush=True)
        for severity in SEVERITIES:
            sims = []
            for img, orig_emb in zip(originals, orig_embeds):
                corrupted = fn(img, severity)
                corrupted_emb = pipeline.embed_crop(corrupted, processor, model)
                sims.append(cosine(orig_emb, corrupted_emb))
            print(f"{np.mean(sims):<14.4f}", end="", flush=True)
        print()

    print("\nLower cosine similarity = bigger embedding shift = more 'clearly bad' to the gate.")
    print("A good target range is where similarity drops meaningfully below ~0.98 without cratering near 0")
    print("(near 0 means the image no longer resembles a real degraded photo of a product at all).")


if __name__ == "__main__":
    main()
