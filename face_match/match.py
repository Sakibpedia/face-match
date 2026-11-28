"""Threshold-based matching and calibration for face embeddings."""

from __future__ import annotations

import numpy as np

def _norm(a):
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[None, :]
    return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)

def cosine_matrix(a, b):
    return _norm(a) @ _norm(b).T

def verify(a: np.ndarray, b: np.ndarray, threshold: float = 0.6) -> bool:
    """Return whether two normalized embeddings belong to the same subject."""
    return float(cosine_matrix(a, b)[0, 0]) >= threshold

def identify(probe: np.ndarray, gallery: np.ndarray, ids, threshold: float = 0.6):
    """Return ``(subject_id, score)`` or ``None`` when nothing clears the bar."""
    scores = cosine_matrix(probe, gallery)[0]
    best = int(np.argmax(scores))
    return (ids[best], float(scores[best])) if scores[best] >= threshold else None

def eer(scores, labels) -> float:
    """Approximate equal-error rate from genuine/impostor scores."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    candidates = np.unique(scores)
    best, best_gap = 0.0, float("inf")
    for t in candidates:
        fpr = float(np.mean(scores[~labels] >= t))
        fnr = float(np.mean(scores[labels] < t))
        if abs(fpr - fnr) < best_gap:
            best, best_gap = (fpr + fnr) / 2, abs(fpr - fnr)
    return best
