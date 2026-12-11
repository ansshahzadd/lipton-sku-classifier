"""
Parity harness -- capture a per-crop decision snapshot across a fixed set
of real shelf images, then re-run and diff against it after any pipeline
change (loader caching, inference_mode, batched DINO, resident cosine
gallery, ...). Any crop whose final decision differs from the golden run
gets flagged for individual review before the change ships.

This is the guardrail the latency work runs behind: "should be safe" isn't
good enough when a change (e.g. batching) can shift floating-point results
in the last few bits and a crop sitting right on a threshold flips between
two decisions. Run `capture` once against the current, un-optimized
pipeline; run `check` after every change from then on.

Usage (from backend/):
  ./.venv/bin/python -m scripts.parity_harness capture
  ./.venv/bin/python -m scripts.parity_harness check
  ./.venv/bin/python -m scripts.parity_harness check --golden scripts/parity/golden.json --n 15
"""

import argparse
import json
import os
import random
import sys
import time

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline  # noqa: E402
import timing  # noqa: E402

IMAGES_DIR = "/home/ans.shahzad@vaival.tech/Pictures/testing-images/lipton-sku/images"
PARITY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parity")
DEFAULT_GOLDEN = os.path.join(PARITY_DIR, "golden.json")
DEFAULT_N = 10
DEFAULT_SEED = 42

# A crop this close to the gate/classify threshold it just cleared (or
# missed) is one a floating-point-level change (different batch size ->
# different GEMM kernel -> last-bit-different embedding) could plausibly
# flip, even on a run that shows zero decision changes. Flagged as an
# early warning, separate from an actual observed flip.
BOUNDARY_EPSILON = 0.01


def _select_images(images_dir, n, seed):
    all_files = sorted(
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    rng = random.Random(seed)
    return sorted(rng.sample(all_files, min(n, len(all_files))))


def _load_models():
    return {
        "catalog": pipeline.load_catalog(),
        "reject_gate": pipeline.load_reject_gate(),
        "bp_gate": pipeline.load_bp_target_gate(),
        "sku_head": pipeline.load_sku_head(),
        "processor_model": pipeline.load_dinov3_model(),
        "keywords": pipeline.load_keywords(),
        "keywords_ar": pipeline.load_keywords_ar(),
        "size_specs": pipeline.load_size_specs(),
        "ocr_model_en": pipeline.load_ocr_model_en(),
        "ocr_model_ar": pipeline.load_ocr_model_ar(),
    }


def capture_records(images_dir, filenames):
    """Runs the real pipeline code path (run_detection + classify_crop,
    exactly as process_shelf_image calls them) over `filenames` and returns
    one flat list of per-crop records plus a per-image summary."""
    m = _load_models()
    processor, dino_model = m["processor_model"]

    records = []
    image_summaries = []

    for fname in filenames:
        path = os.path.join(images_dir, fname)
        with open(path, "rb") as f:
            image_bytes = f.read()

        t = timing.Timings()
        t0 = time.perf_counter()
        crop_imgs, crop_boxes, width, height = pipeline.run_detection(image_bytes, t)
        with t.measure("embed"):
            embeddings = pipeline.embed_crops_batch(crop_imgs, processor, dino_model)

        for i, (crop_img, box, embedding) in enumerate(zip(crop_imgs, crop_boxes, embeddings)):
            row = pipeline.classify_crop(
                crop_img, embedding, m["catalog"],
                m["reject_gate"], m["bp_gate"], m["sku_head"],
                m["ocr_model_en"], m["ocr_model_ar"],
                m["keywords"], m["keywords_ar"], m["size_specs"], t,
            )
            steps_by_stage = {s["stage"]: s for s in row["steps"]}
            ocr_step = steps_by_stage.get("ocr")
            records.append({
                "image": fname,
                "crop_index": i,
                "box": list(box),
                "decision": row["decision"],
                "matched_class": row["matched_class"],
                "top_class": row["top_class"],
                "top_score": row["top_score"],
                "margin": row["margin"],
                "scoring_mode": row["scoring_mode"],
                "reject_gate": steps_by_stage.get("reject_gate"),
                "bp_gate": steps_by_stage.get("bp_gate"),
                "sku_head": steps_by_stage.get("sku_head"),
                "ocr": {
                    "text_bicubic_en": ocr_step["text_bicubic_en"],
                    "text_clahe_en": ocr_step["text_clahe_en"],
                    "text_bicubic_ar": ocr_step["text_bicubic_ar"],
                    "text_clahe_ar": ocr_step["text_clahe_ar"],
                } if ocr_step else None,
            })

        elapsed = time.perf_counter() - t0
        image_summaries.append({
            "image": fname,
            "n_detections": t.n_detections,
            "m_ocr_attempts": t.m_ocr_attempts,
            "seconds": elapsed,
        })
        print(f"  {fname}: {t.n_detections} detections, {t.m_ocr_attempts} reached OCR, {elapsed:.1f}s", flush=True)

    return records, image_summaries


def cmd_capture(args):
    filenames = _select_images(args.images_dir, args.n, args.seed)
    print(f"Capturing golden parity file over {len(filenames)} images (seed={args.seed}): {filenames}")
    records, image_summaries = capture_records(args.images_dir, filenames)
    payload = {
        "images_dir": args.images_dir,
        "filenames": filenames,
        "seed": args.seed,
        "image_summaries": image_summaries,
        "records": records,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    total_seconds = sum(s["seconds"] for s in image_summaries)
    print(f"\nCaptured {len(records)} crop records across {len(filenames)} images "
          f"({total_seconds:.1f}s total) -> {args.out}")


def _key(record):
    return (record["image"], record["crop_index"])


def _boundary_flag(step):
    if not step or not step.get("active") or step.get("score") is None or step.get("threshold") is None:
        return None
    score, threshold = step["score"], step["threshold"]
    if abs(score - threshold) <= BOUNDARY_EPSILON * max(threshold, 1e-6):
        return f"score {score:.4f} within {BOUNDARY_EPSILON} of threshold {threshold}"
    return None


def _diff(golden_records, new_records):
    golden_by_key = {_key(r): r for r in golden_records}
    new_by_key = {_key(r): r for r in new_records}

    changed, missing, added, near_boundary = [], [], [], []

    for key, g in golden_by_key.items():
        n = new_by_key.get(key)
        if n is None:
            missing.append(key)
            continue
        if g["decision"] != n["decision"] or g["matched_class"] != n["matched_class"]:
            changed.append((key, g, n))

    for key in new_by_key:
        if key not in golden_by_key:
            added.append(key)

    for key, n in new_by_key.items():
        for stage in ("reject_gate", "bp_gate", "sku_head"):
            flag = _boundary_flag(n.get(stage))
            if flag:
                near_boundary.append((key, stage, flag))

    return changed, missing, added, near_boundary


def cmd_check(args):
    with open(args.golden) as f:
        golden = json.load(f)

    filenames = golden["filenames"]
    print(f"Re-running the golden image set ({len(filenames)} images) for comparison against {args.golden}")
    new_records, image_summaries = capture_records(golden["images_dir"], filenames)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({
                "images_dir": golden["images_dir"], "filenames": filenames,
                "seed": golden["seed"], "image_summaries": image_summaries,
                "records": new_records,
            }, f, indent=2)

    changed, missing, added, near_boundary = _diff(golden["records"], new_records)

    print("\n" + "=" * 78)
    print(f"PARITY CHECK -- {len(golden['records'])} golden crops vs {len(new_records)} new crops")
    print("=" * 78)
    print(f"Decision changed:     {len(changed)}")
    print(f"Missing (dropped):    {len(missing)}")
    print(f"Added (new crops):    {len(added)}")
    print(f"Near a threshold:     {len(near_boundary)}  (informational -- decision did NOT necessarily change)")

    if changed:
        print("\n--- DECISION CHANGES (investigate each before shipping) ---")
        for key, g, n in changed:
            image, idx = key
            print(f"  {image} crop #{idx}: {g['decision']}/{g['matched_class']} -> {n['decision']}/{n['matched_class']}")
            print(f"    top_score {g['top_score']:.4f} -> {n['top_score']:.4f}, margin {g['margin']:.4f} -> {n['margin']:.4f}")

    if missing:
        print("\n--- MISSING CROPS (detection count dropped) ---")
        for image, idx in missing:
            print(f"  {image} crop #{idx}")

    if added:
        print("\n--- NEW CROPS (detection count increased) ---")
        for image, idx in added:
            print(f"  {image} crop #{idx}")

    if near_boundary:
        print("\n--- NEAR-THRESHOLD SCORES (informational) ---")
        for (image, idx), stage, flag in near_boundary:
            print(f"  {image} crop #{idx} [{stage}]: {flag}")

    print("=" * 78)
    if changed or missing or added:
        print("RESULT: NOT clean -- do not ship this change until every row above is reviewed.")
        sys.exit(1)
    print("RESULT: clean -- zero decision drift against the golden run.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_capture = sub.add_parser("capture", help="Run the current pipeline and write a new golden file.")
    p_capture.add_argument("--images-dir", default=IMAGES_DIR)
    p_capture.add_argument("--n", type=int, default=DEFAULT_N)
    p_capture.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_capture.add_argument("--out", default=DEFAULT_GOLDEN)
    p_capture.set_defaults(func=cmd_capture)

    p_check = sub.add_parser("check", help="Re-run the golden image set and diff against it.")
    p_check.add_argument("--golden", default=DEFAULT_GOLDEN)
    p_check.add_argument("--out", default=None, help="Optionally save the new run's records too.")
    p_check.set_defaults(func=cmd_check)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
