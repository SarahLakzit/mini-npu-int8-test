"""Per-channel symmetric INT8 quantization (weights only).

This mirrors what the Mini-NPU's number format means for a real model:
each output row of a weight matrix gets its own scale, values are rounded
to the nearest integer in [-127, 127], and storage is 8 bits per weight.
Activations stay in floating point here — this experiment isolates the
*weight storage* error only (activation quantization is future work).
"""

import numpy as np

INT8_MIN = -127  # symmetric range; -128 is unused
INT8_MAX = 127


def quantize_per_channel(weight):
    """Quantize a (out_features, in_features) float matrix.

    Returns (q, scale): int8 matrix and one float32 scale per output row.
    """
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("weight must be two-dimensional")
    scale = np.abs(w).max(axis=1).astype(np.float32) / float(INT8_MAX)
    scale[scale == 0.0] = 1.0  # all-zero rows: any scale works, avoid /0
    q = np.clip(np.round(w / scale[:, None]), INT8_MIN, INT8_MAX).astype(np.int8)
    return q, scale


def dequantize(q, scale):
    """Map quantized integers back to floats: w' = q * scale."""
    q = np.asarray(q)
    scale = np.asarray(scale, dtype=np.float32)
    if q.ndim != 2 or scale.shape != (q.shape[0],):
        raise ValueError("shape mismatch between q and scale")
    return q.astype(np.float32) * scale[:, None]


def roundtrip(weight):
    """quantize -> dequantize in one step."""
    q, scale = quantize_per_channel(weight)
    return dequantize(q, scale)
