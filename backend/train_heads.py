"""
train_heads.py

Trains the small heads that sit on top of frozen DINOv3 embeddings:

    SKU_32CLASS_DINOV3_MLP.pt        -- Stage 4, 32-way classifier
    REJECT_GATE_DINOV3_MLP_V3.pt     -- Stage 3a, is this crop usable?
    BP_TARGET_GATE_DINOV3_LOGREG.joblib -- Stage 3b, is this a Lipton product?

IMPORTANT -- READ BEFORE RUNNING: only the SKU head can actually be trained
from generated_dataset/ as it exists today. The other two need NEGATIVE
data that hasn't been collected yet:

  - Reject gate needs BAD crops (blurry, occluded, partial, background-
    heavy) labeled invalid, alongside the good crops labeled valid.
    generated_dataset/ only contains crops that already passed cosine
    matching -- there is no invalid-crop set yet.

  - BP target gate needs NON-Lipton crops (competitor products, especially
    ones that look similar -- other brands' tea boxes/bags) labeled
    non-target, alongside the 32 Lipton classes labeled target.
    generated_dataset/ only contains Lipton-matched crops -- there is no
    competitor-product set yet.

Both functions below are written and ready to run the moment that data
exists (point --invalid-crops / --competitor-crops at the right folders).
Until then, this script trains and saves ONLY the SKU head, and prints an
explicit note explaining why the other two are skipped -- it will not
silently produce a gate trained on the wrong thing.

USAGE:
    python train_heads.py --dataset generated_dataset --catalog catalog_32class.txt

    # once you have negative data collected:
    python train_heads.py --dataset generated_dataset --catalog catalog_32class.txt \\
        --invalid-crops bad_crops/ --competitor-crops competitor_crops/
"""

import os
import re
import hashlib
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.linear_model import LogisticRegression

import pipeline
from model_heads import MLPHead, OneClassBPGate


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# Matches the manifest's crop_id scheme: "{image_stem}_det{NNN}.jpg" ->
# source_image = everything before the last "_detNNN" segment. This is
# what makes the TRAIN/VAL split leakage-safe -- splitting by crop would
# let near-duplicate crops from the SAME shelf photo land on both sides.
_DET_SUFFIX = re.compile(r"_det\d+$")


def source_image_of(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    return _DET_SUFFIX.sub("", stem)


# =============================================================================
# DATA LOADING
# =============================================================================

def collect_class_folders(dataset_dir: str):
    """generated_dataset/{class}/*.jpg -> [(path, class_name, filename), ...].
    Skips _REJECTED, _debug_boxes, _REVIEW and any other underscore-prefixed
    folder -- those are review/debug artifacts, not labeled training data."""
    records = []
    for entry in sorted(os.listdir(dataset_dir)):
        folder = os.path.join(dataset_dir, entry)
        if not os.path.isdir(folder) or entry.startswith("_"):
            continue
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(IMAGE_EXTENSIONS):
                records.append((os.path.join(folder, fname), entry, fname))
    return records


def collect_images(folder: str):
    """Returns [path, ...] for a folder that is EITHER flat (images directly
    inside) OR class-subfoldered like generated_dataset/. The binary gates
    only care which side of the boundary an image is on, not its SKU, so
    either layout is valid input for them -- collect_class_folders() alone
    silently returns nothing for a flat folder, which would train a gate on
    one class."""
    paths = [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]
    paths.extend(p for p, _, _ in collect_class_folders(folder))
    return paths


def drop_exact_duplicates(paths, label=""):
    """Byte-identical images are common in scraped/staged crop folders, and a
    duplicate spanning TRAIN and VAL is straight leakage -- the model is
    scored on a picture it memorized. The guide's section 02 calls this out
    directly ("remove leakage before celebrating accuracy"), so drop dupes
    up front rather than trusting a random split to separate them."""
    seen, unique = {}, []
    for p in paths:
        with open(p, "rb") as fh:
            digest = hashlib.md5(fh.read()).hexdigest()
        if digest in seen:
            continue
        seen[digest] = p
        unique.append(p)
    dropped = len(paths) - len(unique)
    if dropped:
        print(f"  [{label}] dropped {dropped} byte-identical duplicate(s), "
              f"{len(unique)} unique remain")
    return unique


def embed_paths_batched(paths, processor, model, batch_size=32, label=""):
    """Same embeddings as pipeline.embed_crop(), but batched.

    embed_crop() is a one-image wrapper around embed_crops_batch(), so calling
    it per file runs a batch-of-1 forward pass per image -- for a few thousand
    crops on CPU that is the difference between minutes and the better part of
    an hour. The math is identical (same processor, same CLS token, same L2
    normalization); only the batch dimension changes."""
    out = []
    for start in range(0, len(paths), batch_size):
        chunk_paths = paths[start:start + batch_size]
        chunk_imgs = [Image.open(p).convert("RGB") for p in chunk_paths]
        out.extend(pipeline.embed_crops_batch(chunk_imgs, processor, model))
        print(f"  [{label}] embedded {min(start + batch_size, len(paths))}/{len(paths)}...")
    return np.stack(out).astype(np.float32)


def leakage_safe_split(records, val_frac=0.2, test_frac=0.1, seed=13):
    """
    Splits by SOURCE IMAGE, not by crop -- per the guide's section 02
    discipline. All crops from the same shelf photo land in the same split,
    so a near-duplicate of a TRAIN crop can never leak into VAL or TEST.
    """
    by_source = defaultdict(list)
    for path, cls, fname in records:
        by_source[source_image_of(fname)].append((path, cls))

    sources = sorted(by_source.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(sources)

    n = len(sources)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))

    test_sources = set(sources[:n_test])
    val_sources = set(sources[n_test:n_test + n_val])
    train_sources = set(sources[n_test + n_val:])

    assert train_sources.isdisjoint(val_sources)
    assert train_sources.isdisjoint(test_sources)
    assert val_sources.isdisjoint(test_sources)

    def flatten(src_set):
        out = []
        for s in src_set:
            out.extend(by_source[s])
        return out

    train = flatten(train_sources)
    val = flatten(val_sources)
    test = flatten(test_sources)

    print(f"[split] {n} source images -> "
          f"train {len(train_sources)} ({len(train)} crops), "
          f"val {len(val_sources)} ({len(val)} crops), "
          f"test {len(test_sources)} ({len(test)} crops)")

    return train, val, test


# =============================================================================
# EMBEDDING EXTRACTION -- reuses pipeline.py's own function for parity
# =============================================================================

def extract_embeddings(records, processor, model, label=""):
    """records: [(path, class_name), ...]. Returns (X, y_class_names).
    Uses pipeline.embed_crop() directly -- the SAME extraction path live
    inference uses (CLS token via last_hidden_state[0][0], L2-normalized).
    A training script computing embeddings any other way would silently
    train on features that don't match what the server sees at inference
    time, which is exactly the crop/feature-parity failure the guide
    warns about repeatedly."""
    X, y = [], []
    total = len(records)
    for i, (path, cls) in enumerate(records):
        if i % 200 == 0:
            print(f"  [{label}] embedding {i}/{total}...")
        img = Image.open(path).convert("RGB")
        emb = pipeline.embed_crop(img, processor, model)
        X.append(emb)
        y.append(cls)
    return np.stack(X).astype(np.float32), y


# =============================================================================
# SKU HEAD (Stage 4) -- trainable today from generated_dataset/
# =============================================================================

def train_sku_head(dataset_dir, catalog_path, out_path, epochs=200, lr=1e-3, batch_size=64):
    catalog = [l.strip() for l in open(catalog_path, encoding="utf-8") if l.strip()]
    class_to_idx = {c: i for i, c in enumerate(catalog)}

    records = collect_class_folders(dataset_dir)
    unknown = sorted({cls for _, cls, _ in records if cls not in class_to_idx})
    if unknown:
        raise SystemExit(
            f"Found folders not in {catalog_path}: {unknown}. "
            f"Fix the catalog or the folder names before training."
        )

    train, val, test = leakage_safe_split(records)

    print("Loading DINOv3 (frozen)...")
    processor, model = pipeline.load_dinov3_model()

    X_train, y_train_names = extract_embeddings(train, processor, model, "train")
    X_val, y_val_names = extract_embeddings(val, processor, model, "val")

    y_train = np.array([class_to_idx[c] for c in y_train_names])
    y_val = np.array([class_to_idx[c] for c in y_val_names])

    # Class sizes in this dataset range from single digits to 100+
    # (Lipton Bags Extra Strong 100 TB alone dwarfs several other classes).
    # Plain CrossEntropyLoss lets the largest classes dominate every
    # gradient step, so small classes never get a decision boundary --
    # this is what produced the flat 0.00 accuracy on completely
    # unrelated, easily-distinguishable classes last run. Inverse-frequency
    # weighting gives every class comparable influence regardless of how
    # many training crops it has.
    counts = np.bincount(y_train, minlength=len(catalog)).astype(np.float32)
    counts[counts == 0] = 1.0  # avoid div-by-zero for any class missing from TRAIN
    class_weights = counts.sum() / (len(catalog) * counts)
    class_weights = torch.from_numpy(class_weights).float()

    print("\nTRAIN examples per class (imbalance driving the reweighting above):")
    for idx, cls in enumerate(catalog):
        n = int(counts[idx]) if counts[idx] > 0 else 0
        print(f"  {cls:45s}  n={n:4d}  weight={class_weights[idx]:.2f}")

    head = MLPHead(in_dim=pipeline.EMBED_DIM, hidden_dim=256, out_dim=len(catalog))
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    Xt = torch.from_numpy(X_train)
    yt = torch.from_numpy(y_train).long()
    Xv = torch.from_numpy(X_val)
    yv_np = y_val

    # Mini-batching: full-batch gradient descent gave only `epochs` total
    # optimizer steps (60, in the first run) regardless of dataset size.
    # With ~3,300 TRAIN crops, that's nowhere near enough updates for the
    # smaller classes to meaningfully influence the decision boundary.
    # Batching gives len(train)/batch_size steps PER epoch instead of one.
    from torch.utils.data import TensorDataset, DataLoader
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True)

    best_val_acc = -1.0
    best_state = None
    patience, no_improve = 20, 0

    for epoch in range(epochs):
        head.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(head(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        scheduler.step()
        epoch_loss /= len(loader.dataset)

        head.eval()
        with torch.no_grad():
            val_logits = head(Xv)
            val_pred = val_logits.argmax(dim=-1).numpy()
        val_acc = float((val_pred == yv_np).mean())

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:3d}  loss={epoch_loss:.4f}  val_acc={val_acc:.4f}")

        if no_improve >= patience:
            print(f"  no VAL improvement for {patience} epochs -- stopping early at epoch {epoch}")
            break

    head.load_state_dict(best_state)
    head.eval()

    # Per-class VAL breakdown -- an aggregate accuracy number can hide a
    # class that's failing entirely inside a good-looking average.
    print("\nPer-class VAL accuracy:")
    with torch.no_grad():
        val_pred = head(Xv).argmax(dim=-1).numpy()
    for idx, cls in enumerate(catalog):
        mask = yv_np == idx
        n = int(mask.sum())
        if n == 0:
            print(f"  {cls:45s}  (no VAL examples)")
            continue
        acc = float((val_pred[mask] == idx).mean())
        flag = "  <-- weak" if acc < 0.7 else ""
        print(f"  {cls:45s}  n={n:3d}  acc={acc:.2f}{flag}")

    print(f"\nBest VAL accuracy: {best_val_acc:.4f}")
    torch.save(head, out_path)
    print(f"Saved: {out_path}")
    print("TEST set was not touched -- run a separate one-shot TEST eval "
          "only once you're done tuning, per the guide's discipline.")


# =============================================================================
# REJECT GATE (Stage 3a) -- needs invalid-crop data, not yet collected
# =============================================================================

def train_reject_gate(valid_dir, invalid_dir, out_path, cache_path=None,
                      epochs=200, lr=1e-3, batch_size=64, seed=7):
    """
    valid_dir:   crops that SHOULD reach the rest of the cascade (label 1).
    invalid_dir: crops that should be dropped at Stage 3a (label 0).

    Both folders may be flat or class-subfoldered.

    LABEL CONTRACT: pipeline.reject_gate_score() returns sigmoid(gate(x))
    directly as valid_prob and rejects when it falls BELOW
    REJECT_GATE_THRESHOLD. So class 1 must mean "valid" in the saved model.
    Flipping the labels would invert the gate silently: every good crop
    would be dropped and nothing downstream would report why.

    WHAT THE NEGATIVE SET MEANS: this gate learns exactly the boundary its
    two folders describe, and nothing more. Point invalid_dir at degraded
    crops and it learns crop quality; point it at a different brand and it
    learns brand identity, which is Stage 3b's job. The printout below
    names both folders so the saved model's meaning stays traceable.
    """
    valid_paths = drop_exact_duplicates(collect_images(valid_dir), "valid")
    invalid_paths = drop_exact_duplicates(collect_images(invalid_dir), "invalid")

    if len(valid_paths) < 20 or len(invalid_paths) < 20:
        raise SystemExit(
            f"Need >=20 unique crops per side; got {len(valid_paths)} valid "
            f"({valid_dir}) and {len(invalid_paths)} invalid ({invalid_dir})."
        )

    print(f"[reject gate] valid={valid_dir} ({len(valid_paths)})  "
          f"invalid={invalid_dir} ({len(invalid_paths)})  "
          f"ratio {len(valid_paths) / len(invalid_paths):.1f}:1")

    paths = valid_paths + invalid_paths
    y = np.array([1] * len(valid_paths) + [0] * len(invalid_paths), dtype=np.float32)

    X = None
    if cache_path and os.path.isfile(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if list(cached["paths"]) == paths:
            X = cached["X"]
            print(f"  reusing cached embeddings from {cache_path}")
        else:
            print(f"  {cache_path} does not match the current file list -- re-embedding")
    if X is None:
        processor, model = pipeline.load_dinov3_model()
        X = embed_paths_batched(paths, processor, model, label="reject-gate")
        if cache_path:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            np.savez_compressed(cache_path, X=X, paths=np.array(paths))
            print(f"  cached embeddings -> {cache_path}")

    # Group-safe, stratified split (guide section 02: "remove leakage before
    # celebrating accuracy"). A synthetic invalid crop is a corrupted
    # derivative of one specific valid crop -- its filename carries that
    # source's stem as a "{source_stem}__{corruption}" prefix. Group by that
    # source stem so a valid crop and its corrupted sibling always land on
    # the same side of the split; otherwise the model could be evaluated on
    # a VAL crop whose near-identical (same underlying photo) counterpart it
    # already saw in TRAIN, inflating VAL accuracy the same way an
    # unremoved near-duplicate shelf photo would. Real (non-synthetic)
    # invalid crops have no such sibling, so each gets its own group.
    def group_of(path, label):
        stem = os.path.splitext(os.path.basename(path))[0]
        if "__" in stem:
            return "src:" + stem.split("__", 1)[0]
        return ("src:" if label == 1 else "real:") + stem

    groups = np.array([group_of(p, lbl) for p, lbl in zip(paths, y)])

    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for cls in (0, 1):
        cls_idx = np.where(y == cls)[0]
        cls_groups = sorted(set(groups[cls_idx]))
        rng.shuffle(cls_groups)
        cut = max(1, int(len(cls_groups) * 0.8))
        train_groups = set(cls_groups[:cut])
        for i in cls_idx:
            (train_idx if groups[i] in train_groups else val_idx).append(i)
    train_idx, val_idx = np.array(train_idx), np.array(val_idx)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    print(f"  TRAIN {len(y_train)} ({int(y_train.sum())} valid) | "
          f"VAL {len(y_val)} ({int(y_val.sum())} valid)")

    # From zero: fresh MLPHead, no weights loaded from the previous .pt.
    torch.manual_seed(seed)
    gate = MLPHead(in_dim=pipeline.EMBED_DIM, hidden_dim=128, out_dim=1)
    optimizer = torch.optim.Adam(gate.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Upweight the minority side with per-sample weights on an unreduced
    # loss rather than pos_weight, which would require flipping the labels
    # and so would invert the inference contract described above.
    n_valid = int((y_train == 1).sum())
    n_invalid = int((y_train == 0).sum())
    weight_valid = 1.0
    weight_invalid = n_valid / max(n_invalid, 1)
    print(f"  per-sample loss weight: valid=1.00, invalid={weight_invalid:.2f}")

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    Xt = torch.from_numpy(X_train)
    yt = torch.from_numpy(y_train).unsqueeze(1)      # 1 = valid
    sample_w = torch.where(yt == 1, weight_valid, weight_invalid)
    Xv = torch.from_numpy(X_val)

    from torch.utils.data import TensorDataset, DataLoader
    loader = DataLoader(TensorDataset(Xt, yt, sample_w),
                        batch_size=min(batch_size, len(Xt)), shuffle=True)

    best_auc, best_state = -1.0, None
    patience, no_improve = 20, 0

    for epoch in range(epochs):
        gate.train()
        for xb, yb, wb in loader:
            optimizer.zero_grad()
            loss = (criterion(gate(xb), yb) * wb).mean()
            loss.backward()
            optimizer.step()
        scheduler.step()

        gate.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(gate(Xv)).squeeze(-1).numpy()
        auc = roc_auc_score(y_val, val_probs)

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in gate.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0:
            print(f"  epoch {epoch:3d}  val_auc={auc:.4f}")

        if no_improve >= patience:
            print(f"  no VAL improvement for {patience} epochs -- stopping early at epoch {epoch}")
            break

    gate.load_state_dict(best_state)
    gate.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(gate(Xv)).squeeze(-1).numpy()

    # precision_recall_curve treats the LARGER label as positive, i.e.
    # valid -- but this gate exists to catch the INVALID side. Compute on
    # the flipped inputs so "positive" means invalid, then convert the
    # chosen threshold back into valid_prob space, which is what
    # reject_gate_score() returns and REJECT_GATE_THRESHOLD compares to.
    precisions, recalls, thresholds = precision_recall_curve(1 - y_val, 1 - val_probs)
    f1 = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    suggested_threshold = float(1 - thresholds[best_idx]) if len(thresholds) else 0.5

    print(f"\nVAL AUC: {best_auc:.4f}")
    print(f"Suggested threshold (max F1 on the invalid class, in valid_prob space): "
          f"{suggested_threshold:.3f}")

    # The number that actually matters in production: how many good crops
    # this gate would drop before they ever reach the BP gate or SKU head.
    for thr in sorted({pipeline.REJECT_GATE_THRESHOLD, round(suggested_threshold, 3)}):
        kept = val_probs >= thr
        tp = int((kept & (y_val == 1)).sum())      # valid, correctly kept
        fn = int((~kept & (y_val == 1)).sum())     # valid, wrongly rejected
        fp = int((kept & (y_val == 0)).sum())      # invalid, wrongly kept
        tn = int((~kept & (y_val == 0)).sum())     # invalid, correctly rejected
        print(f"  @thr={thr:.3f}: valid kept {tp}/{tp + fn} ({tp / max(tp + fn, 1):.1%}), "
              f"invalid caught {tn}/{tn + fp} ({tn / max(tn + fp, 1):.1%})")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(gate, out_path)
    print(f"Saved: {out_path}")


# =============================================================================
# BP TARGET GATE (Stage 3b) -- needs competitor-crop data, not yet collected
# =============================================================================

def train_bp_target_gate(target_dir, competitor_dir, out_path, cache_path=None, seed=11):
    """
    target_dir:      Lipton/BP product crops -- either a flat folder or a
                      class-subfoldered one like generated_dataset/.
    competitor_dir:   NON-Lipton product crops, ideally including visually
                      similar competitor tea/bag packaging -- the guide is
                      explicit that near-brand confusions, not random
                      unrelated objects, are what make this gate useful.

    LABEL CONTRACT: pipeline.bp_target_gate_score() reads
    predict_proba(...)[0, 1] and compares it against
    BP_TARGET_GATE_THRESHOLD, treating it as P(is a BP target). So class 1
    MUST be target here. Flipping these labels inverts the gate in
    production, and nothing downstream would catch it -- every real Lipton
    product would simply be dropped as NON_TARGET.
    """
    target_paths = drop_exact_duplicates(collect_images(target_dir), "target")
    competitor_paths = drop_exact_duplicates(collect_images(competitor_dir), "non-target")

    if len(target_paths) < 20 or len(competitor_paths) < 20:
        raise SystemExit(
            f"Need >=20 unique crops per side; got {len(target_paths)} target "
            f"({target_dir}) and {len(competitor_paths)} non-target "
            f"({competitor_dir}). Collect real crops -- ideally near-brand "
            f"confusion cases on the non-target side -- before training."
        )

    overlap = set(map(os.path.basename, target_paths)) & set(map(os.path.basename, competitor_paths))
    if overlap:
        print(f"  NOTE: {len(overlap)} filename(s) appear in both folders. "
              f"Contents differ (exact duplicates were dropped above), but "
              f"confirm these are genuinely different crops, not one crop "
              f"labeled both ways.")

    print(f"[bp target gate] {len(target_paths)} target, "
          f"{len(competitor_paths)} non-target "
          f"({len(competitor_paths) / len(target_paths):.1f}:1)")

    paths = target_paths + competitor_paths
    y = np.array([1] * len(target_paths) + [0] * len(competitor_paths))

    if cache_path and os.path.isfile(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if list(cached["paths"]) == paths:
            X = cached["X"]
            print(f"  reusing cached embeddings from {cache_path}")
        else:
            print(f"  {cache_path} does not match the current file list -- re-embedding")
            cached = None
    else:
        cached = None

    if cached is None:
        processor, model = pipeline.load_dinov3_model()
        X = embed_paths_batched(paths, processor, model, label="bp-gate")
        if cache_path:
            # Guide section 03 step 3: save the frozen 768-D embeddings once so
            # threshold/C experiments don't pay the backbone cost again.
            np.savez_compressed(cache_path, X=X, paths=np.array(paths))
            print(f"  cached embeddings -> {cache_path}")

    # Stratified split: a plain shuffle can hand VAL a wildly different
    # target:non-target ratio than TRAIN on an imbalanced set like this,
    # which makes the VAL precision number meaningless.
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        cut = int(len(idx) * 0.8)
        train_idx.extend(idx[:cut])
        val_idx.extend(idx[cut:])
    train_idx, val_idx = np.array(train_idx), np.array(val_idx)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    print(f"  TRAIN {len(y_train)} ({int(y_train.sum())} target) | "
          f"VAL {len(y_val)} ({int(y_val.sum())} target)")

    gate = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    gate.fit(X_train, y_train)

    val_probs = gate.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, val_probs)
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    # BP target gate favors precision -- letting a competitor product
    # through to the 32-class head risks a confident wrong SKU, which the
    # guide weights above everything else. Pick the lowest threshold that
    # still clears 90% precision on VAL, rather than max-F1.
    high_prec = [(p, r, t) for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds)
                 if p >= 0.90]
    if high_prec:
        _, _, suggested_threshold = max(high_prec, key=lambda x: x[1])
    else:
        suggested_threshold = 0.85
        print("  WARNING: no threshold on VAL reaches 90% precision -- "
              "more/better competitor examples needed.")

    print(f"\nVAL AUC: {auc:.4f}")
    print(f"Suggested threshold (>=90% precision, max recall on VAL): "
          f"{suggested_threshold:.3f}")

    # What the gate would actually do in production TODAY, at the threshold
    # pipeline.py currently ships. The guide's error table lists "BP item
    # marked non-target / bp_probability < 0.85" as its own failure class,
    # so the number that matters here is how many real Lipton products this
    # gate would silently drop before they ever reach the SKU head.
    for thr in sorted({pipeline.BP_TARGET_GATE_THRESHOLD, round(suggested_threshold, 3)}):
        pred = val_probs >= thr
        tp = int(((pred == 1) & (y_val == 1)).sum())
        fp = int(((pred == 1) & (y_val == 0)).sum())
        fn = int(((pred == 0) & (y_val == 1)).sum())
        tn = int(((pred == 0) & (y_val == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        print(f"  @thr={thr:.3f}: precision={prec:.3f} recall={rec:.3f} | "
              f"targets wrongly gated out (FN)={fn}/{tp + fn}, "
              f"non-targets let through (FP)={fp}/{fp + tn}")

    print(f"\nGuide's reference value is {pipeline.BP_TARGET_GATE_THRESHOLD} -- update "
          f"BP_TARGET_GATE_THRESHOLD in pipeline.py to whatever YOUR VAL data "
          f"actually supports.")

    import joblib
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    joblib.dump(gate, out_path)
    print(f"Saved: {out_path}")


def train_bp_gate_oneclass(target_dir, out_path, cache_path=None,
                           k=10, reject_percentile=1.0, seed=11):
    """BP target gate from TARGET crops only -- no competitor folder at all.

    Trained by DESCRIBING the target distribution rather than separating two
    classes, so an unseen competitor brand is handled the same as a familiar
    one. Measured by holding out whole competitor families, the two-class
    gate leaks up to 2.6% of an unfamiliar brand at 0.85; this approach
    leaked none.

    The trade is real and goes the other way on familiar competitors: with
    no negatives, nothing pushes the boundary tight against the brands you
    actually face, so near-misses separate less cleanly. Check the VAL
    numbers printed below before shipping it.

    There is no fitting in the usual sense -- the target embeddings ARE the
    model. What is "learned" is the calibration: where to put the cut-off on
    the similarity scale so the configured threshold keeps its meaning.
    """
    paths = drop_exact_duplicates(collect_images(target_dir), "target")
    if len(paths) < 50:
        raise SystemExit(f"Need >=50 unique target crops; got {len(paths)} in {target_dir}")
    print(f"[bp gate: one-class] {len(paths)} target crops, no competitors used")

    X = None
    if cache_path and os.path.isfile(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if list(cached["paths"]) == paths:
            X = cached["X"]
            print(f"  reusing cached embeddings from {cache_path}")
    if X is None:
        processor, model = pipeline.load_dinov3_model()
        X = embed_paths_batched(paths, processor, model, label="bp-gate-1c")
        if cache_path:
            np.savez_compressed(cache_path, X=X, paths=np.array(paths))
            print(f"  cached embeddings -> {cache_path}")

    # Held-out targets, so the calibration percentile is measured on crops
    # the prototypes do not contain. Scoring a crop against itself returns
    # cosine 1.0 and would place the cut-off far too high.
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))
    cut = int(len(X) * 0.85)
    X_proto, X_val = X[idx[:cut]], X[idx[cut:]]
    print(f"  prototypes {len(X_proto)} | held-out targets {len(X_val)}")

    gate = OneClassBPGate(prototypes=X_proto, k=k,
                          reject_percentile=reject_percentile,
                          threshold=pipeline.BP_TARGET_GATE_THRESHOLD)

    val_scores = gate.raw_score(X_val)
    s0 = float(np.percentile(val_scores, reject_percentile))
    spread = float(np.percentile(val_scores, 50) - s0) or 1e-3
    # Slope set so the MEDIAN target sits at ~0.999, giving the curve a sane
    # dynamic range instead of saturating immediately above the cut-off.
    gate.s0, gate.scale = s0, float(np.log(0.999 / 0.001) / spread)

    p_val = gate.predict_proba(X_val)[:, 1]
    thr = pipeline.BP_TARGET_GATE_THRESHOLD
    print(f"\n  similarity at the {reject_percentile}th percentile: {s0:.4f}")
    print(f"  held-out targets passing {thr}: "
          f"{(p_val >= thr).mean():.1%} ({int((p_val >= thr).sum())}/{len(p_val)})")
    print(f"  target score range: min {p_val.min():.3f} "
          f"median {np.median(p_val):.3f} max {p_val.max():.3f}")
    print("\n  NOTE: no competitors were used, so this reports only how many real")
    print("  products survive. Competitor rejection MUST be checked separately on")
    print("  a labelled set -- this number cannot tell you the gate is safe.")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    import joblib
    joblib.dump(gate, out_path)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"\nSaved: {out_path} ({size_mb:.1f} MB -- it stores the prototype embeddings)")


# =============================================================================
# MAIN
# =============================================================================

def main():
    p = argparse.ArgumentParser()
    # Output defaults point at models/ and data/ because that is where
    # pipeline.py's MODELS_DIR / DATA_DIR actually look. Writing a trained
    # artifact to the repo root produces a file the server will never load.
    p.add_argument("--dataset", default="generated_dataset",
                    help="32-class labeled crop folders (the SKU head's TRAIN/VAL source)")
    p.add_argument("--catalog", default="data/catalog_32class.txt")
    p.add_argument("--sku-head-out", default="models/SKU_32CLASS_DINOV3_MLP.pt")
    p.add_argument("--invalid-crops", default=None,
                    help="Folder of bad/unusable crops -- enables reject-gate training")
    p.add_argument("--valid-crops", default=None,
                    help="Folder of good crops for the reject gate's positive side "
                         "(flat or class-subfoldered). Defaults to --dataset.")
    p.add_argument("--reject-gate-out", default="models/REJECT_GATE_DINOV3_MLP_V3.pt")
    p.add_argument("--reject-gate-cache", default="data/reject_gate_embeddings.npz",
                    help="Where to cache the frozen DINOv3 embeddings for reuse")
    p.add_argument("--competitor-crops", default=None,
                    help="Folder of non-Lipton product crops -- enables BP-target-gate training")
    p.add_argument("--target-crops", default=None,
                    help="Folder of Lipton/BP crops for the BP gate's positive side "
                         "(flat or class-subfoldered). Defaults to --dataset.")
    p.add_argument("--bp-gate-out", default="models/BP_TARGET_GATE_DINOV3_LOGREG.joblib")
    p.add_argument("--bp-gate-oneclass", action="store_true",
                    help="Train the BP gate from --target-crops ONLY, with no "
                         "competitor data (one-class). Ignores --competitor-crops.")
    p.add_argument("--bp-gate-k", type=int, default=10,
                    help="One-class: how many nearest target crops to average")
    p.add_argument("--bp-gate-reject-pct", type=float, default=1.0,
                    help="One-class: percentile of target scores placed at the threshold")
    p.add_argument("--bp-gate-cache", default="data/bp_gate_embeddings.npz",
                    help="Where to cache the frozen DINOv3 embeddings for reuse")
    p.add_argument("--skip-sku-head", action="store_true")
    args = p.parse_args()

    if not args.skip_sku_head:
        print("=" * 64)
        print("TRAINING SKU HEAD (Stage 4)")
        print("=" * 64)
        train_sku_head(args.dataset, args.catalog, args.sku_head_out)
    else:
        print("Skipping SKU head (--skip-sku-head).")

    print()
    if args.invalid_crops:
        print("=" * 64)
        print("TRAINING REJECT GATE (Stage 3a)")
        print("=" * 64)
        train_reject_gate(args.valid_crops or args.dataset, args.invalid_crops,
                          args.reject_gate_out, cache_path=args.reject_gate_cache)
    else:
        print("Skipping reject gate: no --invalid-crops folder given.")
        print("  Collect a real set of blurry/occluded/partial crops, then run:")
        print("  python train_heads.py --skip-sku-head --invalid-crops bad_crops/")

    print()
    if args.bp_gate_oneclass:
        print("=" * 64)
        print("TRAINING BP TARGET GATE (Stage 3b) -- ONE-CLASS, target only")
        print("=" * 64)
        train_bp_gate_oneclass(args.target_crops or args.dataset, args.bp_gate_out,
                               cache_path="data/bp_gate_oneclass_embeddings.npz",
                               k=args.bp_gate_k,
                               reject_percentile=args.bp_gate_reject_pct)
    elif args.competitor_crops:
        print("=" * 64)
        print("TRAINING BP TARGET GATE (Stage 3b)")
        print("=" * 64)
        train_bp_target_gate(
            args.target_crops or args.dataset,
            args.competitor_crops,
            args.bp_gate_out,
            cache_path=args.bp_gate_cache,
        )
    else:
        print("Skipping BP target gate: no --competitor-crops folder given.")
        print("  Collect real non-Lipton (ideally near-brand-confusion)")
        print("  product crops, then run:")
        print("  python train_heads.py --skip-sku-head --competitor-crops competitor_crops/")


if __name__ == "__main__":
    main()
