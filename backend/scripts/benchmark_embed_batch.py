"""
Finds the largest EMBED_BATCH_SIZE that's actually safe on THIS machine --
not just one that happens not to crash once, but one with real memory
headroom to spare. This box has thin RAM already (check `free -h` before
running this), so "doesn't crash" isn't a high enough bar on its own: a
batch that pushes the process into swap can look fast in isolation while
quietly slowing down everything else running on the box, or OOM-killing a
neighboring process instead of this one.

Escalates batch size against a real crop set (all crops YOLO finds in one
real shelf image, so the input distribution matches production), and for
each size measures wall time and process RSS. Stops escalating once a size
either throws, or drops available system memory below a safety floor.

Run directly (from backend/):
    ./.venv/bin/python -m scripts.benchmark_embed_batch
    ./.venv/bin/python -m scripts.benchmark_embed_batch --image 17.jpg
"""

import argparse
import os
import resource
import sys
import time

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline  # noqa: E402
import timing  # noqa: E402

IMAGES_DIR = "/home/ans.shahzad@vaival.tech/Pictures/testing-images/lipton-sku/images"
DEFAULT_IMAGE = "17.jpg"
CANDIDATE_SIZES = (1, 8, 16, 32, 64, 96, 128, 192, 256)

# Stop escalating if available system memory (MemAvailable, i.e. what a
# new process could actually get without swapping -- not just MemFree)
# would drop below this after the batch runs. This box was observed with
# ~5.2 GiB available at idle; leave a real margin under that, not just
# "still technically positive".
MIN_AVAILABLE_MB = 1024


def _mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    return None


def _rss_mb():
    # ru_maxrss is KB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--images-dir", default=IMAGES_DIR)
    args = parser.parse_args()

    path = os.path.join(args.images_dir, args.image)
    with open(path, "rb") as f:
        image_bytes = f.read()

    print(f"Loading models...", flush=True)
    processor, dino_model = pipeline.load_dinov3_model()

    t = timing.Timings()
    crop_imgs, crop_boxes, _, _ = pipeline.run_detection(image_bytes, t)
    n = len(crop_imgs)
    print(f"{args.image}: {n} crops detected -- benchmarking batch sizes against these\n", flush=True)

    mem_before_all = _mem_available_mb()
    print(f"{'batch':>6} {'total_s':>9} {'s/crop':>8} {'rss_mb':>8} {'mem_avail_mb':>13}  status")
    print("-" * 66)

    results = []
    for size in CANDIDATE_SIZES:
        if size > n and results:
            # No point testing a batch bigger than the whole crop set more
            # than once -- one such row (size == n rounded up) is useful,
            # further increases test nothing new.
            break
        try:
            t0 = time.perf_counter()
            embeddings = pipeline.embed_crops_batch(crop_imgs, processor, dino_model, batch_size=size)
            elapsed = time.perf_counter() - t0
            assert len(embeddings) == n
            rss = _rss_mb()
            mem_avail = _mem_available_mb()
            status = "ok"
            if mem_avail is not None and mem_avail < MIN_AVAILABLE_MB:
                status = f"STOP -- mem_avail below {MIN_AVAILABLE_MB} MB floor"
            print(f"{size:>6} {elapsed:>9.2f} {elapsed / n:>8.4f} {rss:>8.0f} "
                  f"{mem_avail if mem_avail is not None else -1:>13.0f}  {status}", flush=True)
            results.append((size, elapsed, elapsed / n, rss, mem_avail))
            if status != "ok":
                break
        except Exception as e:
            print(f"{size:>6} {'CRASHED':>9} {'':>8} {'':>8} {'':>13}  {type(e).__name__}: {e}", flush=True)
            break

    if not results:
        print("\nNo batch size completed successfully -- keep EMBED_BATCH_SIZE=1.")
        return

    # Pick the largest size that completed AND still has a real margin
    # under the safety floor (not just barely above it), and that's past
    # the point of meaningful per-crop-time improvement over the size
    # before it (a bigger batch that isn't measurably faster just spends
    # more memory for nothing).
    best = results[0]
    for size, elapsed, per_crop, rss, mem_avail in results:
        if mem_avail is not None and mem_avail < MIN_AVAILABLE_MB * 1.5:
            break
        if per_crop <= best[2] * 1.02:  # allow noise, require a real improvement to move up
            best = (size, elapsed, per_crop, rss, mem_avail)

    print(f"\nRecommended EMBED_BATCH_SIZE = {best[0]} "
          f"({best[2]:.4f}s/crop, {best[3]:.0f} MB RSS, {best[4]:.0f} MB available after)")
    print(f"Mem available before benchmark: {mem_before_all:.0f} MB")


if __name__ == "__main__":
    main()
