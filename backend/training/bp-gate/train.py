"""
File 2: train a new BP target gate (logistic regression, matching the
guide's architecture) on the target+non-target dataset, and evaluate it
head-to-head against the OLD gate on the IDENTICAL held-out split -- so
"how much better" is a fair, apples-to-apples number, not two different
test sets.

Two models get trained, same as the SKU-head work:
  - a "check" model: trained on a leakage-safe TRAIN subset only, scored
    on held-out rows it never saw. This is the only number that estimates
    real generalization.
  - a "final" model: trained on ALL rows (used for the deployable file).
    Its own fit to its own training data is not a generalization estimate.

Run directly (from backend/):
    ./.venv/bin/python "training/bp-gate/train.py"
"""

import json
import os
import random
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(os.path.dirname(OUT_DIR))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

SEED = 0
VAL_FRACTION = 0.2
MIN_VAL_GROUPS = 1
THRESHOLD = 0.85  # the guide's number, unchanged
OLD_GATE_PATH = os.path.join(BACKEND_DIR, "models", "BP_TARGET_GATE_DINOV3_LOGREG.joblib")
BBRL_CLASSES = {"bbrl-100", "bbrl-400g"}

# Same hyperparameters as the existing gate (inspected directly from the
# .joblib earlier this project) -- only the training DATA changes, so any
# difference in results is attributable to the data, not the recipe.
LOGREG_PARAMS = dict(C=1.0, solver="lbfgs", max_iter=2000, class_weight="balanced")


def group_split(groups, labels, val_fraction, min_val_groups, seed):
    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for label in sorted(set(labels)):
        rows = [i for i, l in enumerate(labels) if l == label]
        grps = sorted(set(groups[i] for i in rows))
        rng.shuffle(grps)
        n_val_groups = max(min_val_groups, round(len(grps) * val_fraction))
        n_val_groups = min(n_val_groups, len(grps) - 1) if len(grps) > 1 else 0
        val_groups = set(grps[:n_val_groups])
        for i in rows:
            (val_idx if groups[i] in val_groups else train_idx).append(i)
    return np.array(train_idx), np.array(val_idx)


def evaluate(gate, X, y_true, class_names, threshold=THRESHOLD):
    probs = gate.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, preds, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    accuracy = float((preds == y_true).mean())

    bbrl_mask = np.isin(class_names, list(BBRL_CLASSES)) & (y_true == 1)
    other_target_mask = (y_true == 1) & ~np.isin(class_names, list(BBRL_CLASSES))

    def recall_on(mask):
        if mask.sum() == 0:
            return None
        return float((preds[mask] == 1).mean())

    return {
        "n": int(len(y_true)),
        "accuracy": accuracy,
        "non_target": {"precision": float(precision[0]), "recall": float(recall[0]),
                        "f1": float(f1[0]), "support": int(support[0])},
        "target": {"precision": float(precision[1]), "recall": float(recall[1]),
                   "f1": float(f1[1]), "support": int(support[1])},
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
        "bbrl_recall": recall_on(bbrl_mask),
        "bbrl_n": int(bbrl_mask.sum()),
        "other_target_recall": recall_on(other_target_mask),
        "other_target_n": int(other_target_mask.sum()),
    }


def main():
    data = np.load(os.path.join(OUT_DIR, "embeddings_cache.npz"), allow_pickle=True)
    X = data["embeddings"]
    y = data["labels"]
    groups = data["groups"]
    class_names = data["class_names"]

    print(f"Loaded {len(y)} rows: {int((y==1).sum())} target, {int((y==0).sum())} non-target")

    train_idx, val_idx = group_split(groups, y, VAL_FRACTION, MIN_VAL_GROUPS, SEED)
    print(f"Leakage-safe split: {len(train_idx)} train, {len(val_idx)} held-out")
    print(f"Held-out composition: {int((y[val_idx]==1).sum())} target, {int((y[val_idx]==0).sum())} non-target")

    # ---- CHECK model: train-only, scored on held-out rows it never saw ----
    check_gate = LogisticRegression(**LOGREG_PARAMS)
    check_gate.fit(X[train_idx], y[train_idx])
    new_gate_results = evaluate(check_gate, X[val_idx], y[val_idx], class_names[val_idx])

    # ---- OLD gate, scored on the SAME held-out rows for a fair comparison ----
    old_gate = joblib.load(OLD_GATE_PATH)
    old_gate_results = evaluate(old_gate, X[val_idx], y[val_idx], class_names[val_idx])

    # ---- FINAL model: 100% of data, this is the deployable artifact ----
    final_gate = LogisticRegression(**LOGREG_PARAMS)
    final_gate.fit(X, y)
    final_path = os.path.join(OUT_DIR, "bp_target_gate_new.joblib")
    joblib.dump(final_gate, final_path)

    results = {
        "dataset": {
            "total_rows": int(len(y)),
            "target_rows": int((y == 1).sum()),
            "non_target_rows": int((y == 0).sum()),
            "train_rows": int(len(train_idx)),
            "held_out_rows": int(len(val_idx)),
        },
        "new_gate_held_out": new_gate_results,
        "old_gate_held_out_SAME_SPLIT": old_gate_results,
        "final_gate_path": final_path,
    }

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    def fmt(r, name):
        print(f"\n--- {name} (held-out, n={r['n']}) ---")
        print(f"  accuracy: {r['accuracy']*100:.1f}%")
        print(f"  target    (is-a-Lipton-product):  precision={r['target']['precision']*100:.1f}%  "
              f"recall={r['target']['recall']*100:.1f}%  f1={r['target']['f1']:.3f}  (n={r['target']['support']})")
        print(f"  non-target (correctly rejected):  precision={r['non_target']['precision']*100:.1f}%  "
              f"recall={r['non_target']['recall']*100:.1f}%  f1={r['non_target']['f1']:.3f}  (n={r['non_target']['support']})")
        tn, fp = r["confusion_matrix"][0]
        fn, tp = r["confusion_matrix"][1]
        print(f"  confusion: TN={tn} FP={fp} FN={fn} TP={tp}")
        if r["bbrl_n"]:
            print(f"  BBRL recall (bbrl-100/400g only): {r['bbrl_recall']*100:.1f}%  (n={r['bbrl_n']})")
        if r["other_target_n"]:
            print(f"  Non-BBRL target recall:           {r['other_target_recall']*100:.1f}%  (n={r['other_target_n']})")

    print("\n" + "=" * 78)
    print(f"BP TARGET GATE -- NEW vs OLD, same held-out set, threshold {THRESHOLD}")
    print("=" * 78)
    fmt(old_gate_results, "OLD gate (currently deployed)")
    fmt(new_gate_results, "NEW gate (trained on target+non-target dataset)")
    print(f"\nFinal (100%-data) deployable model saved to: {final_path}")
    print(f"Full results: {os.path.join(OUT_DIR, 'results.json')}")


if __name__ == "__main__":
    main()
