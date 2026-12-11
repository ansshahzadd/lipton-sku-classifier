"""
Harvest non-target crop candidates from real shelf photos, using ONLY the
detector + SKU head classifier (no OCR, no reject/BP gate -- per explicit
instruction: this data must not inherit bias from the components it's
meant to help fix or replace).

For every crop the SKU head does NOT confidently classify (top_score <
0.875 or margin < 0.0), the crop is saved to non_target/ as a *candidate*.
A human is responsible for manually reviewing non_target/ afterward and
removing any real target products that ended up there by mistake (e.g. a
BBRL crop the classifier under-scores) -- no automated check (OCR or
otherwise) is applied here by design.

Crops are produced via the exact same pipeline.run_detection() /
make_recognition_crop() used in production, so they automatically match
the guide's crop-geometry requirements (EXIF-corrected, 3% pad, JPEG
quality 95, no subsampling) and exact detector settings (imgsz 1280,
conf 0.20, iou 0.70, max_det 1000) -- nothing reimplemented here.

Resumable: re-running skips any source image already present in
harvest_log.csv. Stops once TARGET_NON_TARGET candidates have been
collected (roughly matching the ~4,800 positive/target images already
available), so this doesn't have to run through all 770 shelf photos if
it doesn't need to.

Usage (from backend/):
    ./.venv/bin/python "training/bp-gate/harvest_non_target_crops.py"
"""

import csv
import os
import sys
import time
import traceback

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline  # noqa: E402
import timing  # noqa: E402

SHELF_DIR = "/home/ans.shahzad@vaival.tech/Pictures/testing-images/lipton-sku/images"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
NON_TARGET_DIR = os.path.join(OUT_DIR, "non_target")
CLASSIFIED_DIR = os.path.join(OUT_DIR, "classified_target")
LOG_PATH = os.path.join(OUT_DIR, "harvest_log.csv")
TARGET_NON_TARGET = 4800


def already_processed_images():
    if not os.path.isfile(LOG_PATH):
        return set()
    with open(LOG_PATH) as f:
        return {row["source_image"] for row in csv.DictReader(f)}


def main():
    os.makedirs(NON_TARGET_DIR, exist_ok=True)
    os.makedirs(CLASSIFIED_DIR, exist_ok=True)

    catalog = pipeline.load_catalog()
    sku_head = pipeline.load_sku_head()
    if sku_head is None:
        sys.exit("SKU head not found at pipeline.SKU_HEAD_PATH -- can't classify without it.")
    processor, dino_model = pipeline.load_dinov3_model()

    all_files = sorted(
        f for f in os.listdir(SHELF_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    done = already_processed_images()
    files = [f for f in all_files if f not in done]

    total_non_target = len(os.listdir(NON_TARGET_DIR))
    total_classified = len(os.listdir(CLASSIFIED_DIR))
    total_crops = total_non_target + total_classified

    print(f"{len(all_files)} shelf images total, {len(done)} already processed, "
          f"{len(files)} remaining. Resuming with {total_non_target} non-target "
          f"candidates already collected (target: {TARGET_NON_TARGET}).", flush=True)

    if total_non_target >= TARGET_NON_TARGET:
        print("Already at/above target -- nothing to do.")
        return

    log_exists = os.path.isfile(LOG_PATH)
    t0 = time.time()

    with open(LOG_PATH, "a", newline="") as log_f:
        writer = csv.writer(log_f)
        if not log_exists:
            writer.writerow(["source_image", "crop_index", "x1", "y1", "x2", "y2",
                              "top_class", "top_score", "margin", "kept_as"])

        for img_idx, fname in enumerate(files):
            path = os.path.join(SHELF_DIR, fname)
            try:
                with open(path, "rb") as f:
                    image_bytes = f.read()

                t = timing.Timings()
                crop_imgs, crop_boxes, width, height = pipeline.run_detection(image_bytes, t)

                base = os.path.splitext(fname)[0]
                for i, (crop_img, box) in enumerate(zip(crop_imgs, crop_boxes)):
                    embedding = pipeline.embed_crop(crop_img, processor, dino_model)
                    top_class, top_score, margin, _ = pipeline.sku_head_predict(embedding, sku_head, catalog)
                    passes = top_score >= pipeline.EXACT_SKU_THRESHOLD and margin >= pipeline.MARGIN_FLOOR
                    total_crops += 1

                    crop_name = f"{base}_{i:03d}.jpg"
                    if passes:
                        crop_img.save(os.path.join(CLASSIFIED_DIR, crop_name), format="JPEG", quality=95, subsampling=0)
                        kept_as = "classified_target"
                        total_classified += 1
                    else:
                        crop_img.save(os.path.join(NON_TARGET_DIR, crop_name), format="JPEG", quality=95, subsampling=0)
                        kept_as = "non_target_candidate"
                        total_non_target += 1

                    writer.writerow([fname, i, *box, top_class, f"{top_score:.4f}", f"{margin:.4f}", kept_as])
                log_f.flush()
            except Exception as e:
                # One bad image shouldn't kill a 770-image run. Log it to
                # the CSV too (so it still counts as "processed" and won't
                # be retried forever) and move on.
                writer.writerow([fname, -1, "", "", "", "", "ERROR", "", "", f"error: {e}"])
                log_f.flush()
                print(f"  !! {fname} failed, skipping: {e}", flush=True)
                traceback.print_exc()
                continue

            elapsed = time.time() - t0
            rate = (img_idx + 1) / elapsed
            remaining_min = (len(files) - (img_idx + 1)) / rate / 60 if rate > 0 else 0
            print(
                f"[{img_idx + 1}/{len(files)}] {fname}: {len(crop_imgs)} crops "
                f"(running total {total_crops} crops, {total_non_target} non-target candidates) "
                f"-- {rate:.2f} img/s, ETA {remaining_min:.1f} min",
                flush=True,
            )

            if total_non_target >= TARGET_NON_TARGET:
                print(f"\nReached target of {TARGET_NON_TARGET} non-target candidates -- stopping early.")
                break

    print(f"\nDONE. {total_crops} total crops -> "
          f"{total_non_target} non-target candidates in {NON_TARGET_DIR}, "
          f"{total_classified} classified (set aside) in {CLASSIFIED_DIR}")
    print(f"Log: {LOG_PATH}")


if __name__ == "__main__":
    main()
