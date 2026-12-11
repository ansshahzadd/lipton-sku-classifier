"""
Reconstruction of the small head classes checkpoints under backend/models/
are pickled against -- torch.load()/joblib.load() need the exact classes
named below (model_heads.MLPHead, model_heads.OneClassBPGate) to unpickle
them, and the training code that originally defined them isn't part of
this repo's history; train_heads.py (received separately) is what actually
builds new ones and shows the constructor contract each class needs.
"""

import numpy as np
import torch.nn as nn


class MLPHead(nn.Module):
    """Loading an EXISTING checkpoint never calls __init__: torch restores
    `self.net` directly from the pickled instance state, bypassing this
    constructor entirely -- so this signature only matters when
    train_heads.py builds a brand-new head to train from scratch."""

    def __init__(self, in_dim=None, hidden_dim=None, out_dim=None, dropout=0.2):
        super().__init__()
        if in_dim is not None:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_dim),
            )

    def forward(self, x):
        return self.net(x)


class OneClassBPGate:
    """BP target gate (Stage 3b) described by a set of TARGET prototype
    embeddings rather than a learned boundary against negatives -- see
    train_heads.py's train_bp_gate_oneclass for the training/calibration
    side. Reconstructed here from that script's usage contract:

      gate = OneClassBPGate(prototypes=X_proto, k=10,
                             reject_percentile=1.0, threshold=0.85)
      raw = gate.raw_score(X)              # calibration only
      gate.s0, gate.scale = s0, scale      # set once, after calibration
      p = gate.predict_proba(X)[:, 1]      # what bp_target_gate_score() calls

    raw_score(x) = mean cosine similarity to x's k nearest prototypes (a
    kNN novelty score, not a single-nearest-neighbor score -- averaging
    over k smooths out one unusually close/far prototype). predict_proba
    maps that through a sigmoid calibrated so the run that trained this
    file's median target sits at ~0.999 (see the docstring in
    train_bp_gate_oneclass for the exact slope derivation):

      P(target) = sigmoid(scale * (raw_score(x) - s0))

    predict_proba's [:, 1] column is what bp_target_gate_score() reads,
    matching the same calling convention as the old LogisticRegression
    gate -- no other pipeline.py code needs to change for this class to
    work as a drop-in replacement.
    """

    def __init__(self, prototypes, k=10, reject_percentile=1.0, threshold=0.85):
        self.prototypes = self._normalize(np.asarray(prototypes, dtype=np.float32))
        self.k = k
        self.reject_percentile = reject_percentile
        self.threshold = threshold
        # Real values are set right after construction, once VAL scores
        # are known (train_bp_gate_oneclass) -- these are just safe
        # placeholders so an uncalibrated instance doesn't divide by zero.
        self.s0 = 0.0
        self.scale = 1.0

    @staticmethod
    def _normalize(x):
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return x / norms

    def raw_score(self, X):
        X = self._normalize(np.asarray(X, dtype=np.float32))
        sims = X @ self.prototypes.T
        k = min(self.k, sims.shape[1])
        top_k = np.partition(sims, -k, axis=1)[:, -k:]
        return top_k.mean(axis=1)

    def predict_proba(self, X):
        raw = self.raw_score(X)
        p_target = 1.0 / (1.0 + np.exp(-self.scale * (raw - self.s0)))
        return np.stack([1.0 - p_target, p_target], axis=1)
