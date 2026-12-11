"""
Qualitative side-by-side check: run a fresh sample of real shelf photos
through the detector, then score every crop with the OLD and NEW BP target
gate SEPARATELY (same embedding, two different gates) -- no SKU head, no
reject gate, no OCR, per the same "isolate this one component" approach
used for every other gate test in this project.

Produces 4 folders to manually browse and compare:
  comparison/old_gate/target/       old gate said >= 0.85
  comparison/old_gate/non_target/   old gate said < 0.85
  comparison/new_gate/target/       new gate said >= 0.85
  comparison/new_gate/non_target/   new gate said < 0.85

Each saved crop's filename encodes the gate's own score, so sorting by
filename roughly sorts by confidence, and a CSV log lists both gates'
scores side by side per crop for quick disagreement-spotting.

Run directly (from backend/):
    ./.venv/bin/python "training/bp-gate/compare_gates_on_shelf_images.py"
"""

import csv
import os
import random
import sys
import time

import joblib

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline  # noqa: E402
import timing  # noqa: E402

SHELF_DIR = "/home/ans.shahzad@vaival.tech/Pictures/testing-images/lipton-sku/images"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comparison")
OLD_GATE_PATH = os.path.join(BACKEND_DIR, "models", "BP_TARGET_GATE_DINOV3_LOGREG.joblib")
NEW_GATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bp_target_gate_new.joblib")
THRESHOLD = 0.85
N_IMAGES = 25
SEED = 42


def main():
    for gate_name in ("old_gate", "new_gate"):
        for outcome in ("target", "non_target"):
            os.makedirs(os.path.join(OUT_DIR, gate_name, outcome), exist_ok=True)

    old_gate = joblib.load(OLD_GATE_PATH)
    new_gate = joblib.load(NEW_GATE_PATH)
    processor, dino_model = pipeline.load_dinov3_model()

    all_files = sorted(
        f for f in os.listdir(SHELF_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    rng = random.Random(SEED)
    sample = sorted(rng.sample(all_files, N_IMAGES))
    print(f"Sampled {len(sample)} of {len(all_files)} shelf images: {sample}", flush=True)

    log_path = os.path.join(OUT_DIR, "comparison_log.csv")
    total_crops = 0
    agree_target = agree_non_target = disagree = 0
    t0 = time.time()

    with open(log_path, "w", newline="") as log_f:
        writer = csv.writer(log_f)
        writer.writerow(["source_image", "crop_index", "x1", "y1", "x2", "y2",
                          "old_score", "new_score", "old_decision", "new_decision", "agree"])

        for img_idx, fname in enumerate(sample):
            path = os.path.join(SHELF_DIR, fname)
            with open(path, "rb") as f:
                image_bytes = f.read()

            t = timing.Timings()
            crop_imgs, crop_boxes, width, height = pipeline.run_detection(image_bytes, t)
            base = os.path.splitext(fname)[0]

            for i, (crop_img, box) in enumerate(zip(crop_imgs, crop_boxes)):
                embedding = pipeline.embed_crop(crop_img, processor, dino_model)
                old_score = float(old_gate.predict_proba(embedding.reshape(1, -1))[0, 1])
                new_score = float(new_gate.predict_proba(embedding.reshape(1, -1))[0, 1])
                old_decision = "target" if old_score >= THRESHOLD else "non_target"
                new_decision = "target" if new_score >= THRESHOLD else "non_target"
                agree = old_decision == new_decision
                if agree:
                    if old_decision == "target":
                        agree_target += 1
                    else:
                        agree_non_target += 1
                else:
                    disagree += 1
                total_crops += 1

                crop_name = f"{base}_{i:03d}_score{{score:.3f}}.jpg"
                crop_img.save(
                    os.path.join(OUT_DIR, "old_gate", old_decision, crop_name.format(score=old_score)),
                    format="JPEG", quality=95, subsampling=0,
                )
                crop_img.save(
                    os.path.join(OUT_DIR, "new_gate", new_decision, crop_name.format(score=new_score)),
                    format="JPEG", quality=95, subsampling=0,
                )

                writer.writerow([fname, i, *box, f"{old_score:.4f}", f"{new_score:.4f}",
                                  old_decision, new_decision, agree])
            log_f.flush()

            print(f"[{img_idx + 1}/{len(sample)}] {fname}: {len(crop_imgs)} crops "
                  f"(running total {total_crops}, disagreements so far: {disagree})", flush=True)

    elapsed = time.time() - t0
    print(f"\nDONE in {elapsed/60:.1f} min. {total_crops} total crops.")
    print(f"  both gates said target:     {agree_target}")
    print(f"  both gates said non-target: {agree_non_target}")
    print(f"  gates DISAGREED:            {disagree}  <- look at these first")
    print(f"\nFolders to browse: {OUT_DIR}/{{old_gate,new_gate}}/{{target,non_target}}/")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
