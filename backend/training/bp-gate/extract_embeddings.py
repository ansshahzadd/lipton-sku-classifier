"""
File 1: build the embedding cache for BP target-gate training.

Positives ("target"): all 4,799 real Lipton crops from the original 32
per-class folders (read from there directly, not the renamed flat copy in
Pictures/bp-gate-dataset/target -- this way each row keeps its real class
name for a later BBRL-specific breakdown, and reuses the near-duplicate
audit already run against that folder).

Negatives ("non-target"): the 1,482 manually-reviewed real crops in
Pictures/bp-gate-dataset/non-target -- harvested from real shelf photos
via detector + SKU head only (no OCR/gate bias), then hand-checked.

Every row gets a `group` id for a leakage-safe split later:
  - target rows: near-duplicate group from the existing audit report
    (many target images are burst-capture copies of the same few real
    photos -- see training/bp-gate notes elsewhere in this project).
  - non-target rows: each file is its own group (these are independent
    real product crops from different shelf regions, no meaningful
    duplication risk the way the target set has).

Usage (from backend/):
    ./.venv/bin/python "training/bp-gate/extract_embeddings.py"
"""

import json
import os
import sys
import time

import numpy as np
from PIL import Image

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline  # noqa: E402

TARGET_SRC = "/home/ans.shahzad@vaival.tech/Downloads/chup krbe kuttay/dataset"
NON_TARGET_SRC = "/home/ans.shahzad@vaival.tech/Pictures/bp-gate-dataset/non-target"
AUDIT_REPORT = os.path.join(TARGET_SRC, "_audit_report.json")
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "embeddings_cache.npz")


def load_target_groups():
    with open(AUDIT_REPORT) as f:
        report = json.load(f)
    file_to_group = {}
    for cls, info in report["classes"].items():
        for group_idx, group_files in enumerate(info["groups"]):
            for fname in group_files:
                file_to_group[(cls, fname)] = f"{cls}::{group_idx}"
    return file_to_group


def main():
    processor, dino_model = pipeline.load_dinov3_model()
    target_groups = load_target_groups()

    embeddings, labels, groups, class_names, sources = [], [], [], [], []
    t0 = time.time()
    total = 0

    classes = sorted(
        d for d in os.listdir(TARGET_SRC)
        if os.path.isdir(os.path.join(TARGET_SRC, d))
    )
    for cls in classes:
        class_dir = os.path.join(TARGET_SRC, cls)
        files = sorted(f for f in os.listdir(class_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for fname in files:
            with Image.open(os.path.join(class_dir, fname)) as img:
                emb = pipeline.embed_crop(img, processor, dino_model)
            embeddings.append(emb.astype(np.float32))
            labels.append(1)
            groups.append(target_groups.get((cls, fname), f"{cls}::{fname}"))
            class_names.append(cls)
            sources.append("target")
            total += 1
        print(f"[target] {cls:35s} {len(files):4d} done (total {total}, "
              f"{total/(time.time()-t0):.1f} img/s)", flush=True)

    non_target_files = sorted(
        f for f in os.listdir(NON_TARGET_SRC)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    for fname in non_target_files:
        with Image.open(os.path.join(NON_TARGET_SRC, fname)) as img:
            emb = pipeline.embed_crop(img, processor, dino_model)
        embeddings.append(emb.astype(np.float32))
        labels.append(0)
        groups.append(f"non-target::{fname}")
        class_names.append("non-target")
        sources.append("non-target")
        total += 1
        if total % 200 == 0:
            print(f"[non-target] {total} done ({total/(time.time()-t0):.1f} img/s)", flush=True)

    print(f"[non-target] {len(non_target_files)} done", flush=True)

    embeddings = np.stack(embeddings).astype(np.float32)
    np.savez_compressed(
        OUT_PATH,
        embeddings=embeddings,
        labels=np.array(labels, dtype=np.int64),
        groups=np.array(groups),
        class_names=np.array(class_names),
        sources=np.array(sources),
    )
    print(f"\nSaved {len(labels)} rows ({int(np.sum(np.array(labels)==1))} target / "
          f"{int(np.sum(np.array(labels)==0))} non-target) to {OUT_PATH}")


if __name__ == "__main__":
    main()
