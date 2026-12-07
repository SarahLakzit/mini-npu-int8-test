"""Small numeric metrics used by the INT8 experiments."""

import numpy as np


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / denom)


def relative_frobenius_error(reference, approximation):
    """||ref - approx||_F / ||ref||_F — 0 means identical."""
    ref = np.asarray(reference, dtype=np.float64)
    app = np.asarray(approximation, dtype=np.float64)
    denom = np.linalg.norm(ref)
    if denom == 0.0:
        return float(np.linalg.norm(ref - app))
    return float(np.linalg.norm(ref - app) / denom)


def max_abs_error(reference, approximation):
    ref = np.asarray(reference, dtype=np.float64)
    app = np.asarray(approximation, dtype=np.float64)
    return float(np.max(np.abs(ref - app)))


def topk_overlap(logits_a, logits_b, k=5):
    """Fraction of shared entries between the top-k index sets."""
    a = np.asarray(logits_a).ravel()
    b = np.asarray(logits_b).ravel()
    if not 1 <= k <= a.size:
        raise ValueError("k out of range")
    top_a = set(np.argpartition(-a, k - 1)[:k].tolist())
    top_b = set(np.argpartition(-b, k - 1)[:k].tolist())
    return len(top_a & top_b) / float(k)
