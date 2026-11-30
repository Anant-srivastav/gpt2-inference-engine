"""
8-bit quantization of the weights.

A float32 takes 4 bytes. Here each weight is stored as an int8 (1 byte, -127..127)
plus a float "scale", so that  weight ~= int8_value * scale.
One scale per array is the default; per_row=True keeps one scale per row instead,
which fits each row's own range and loses less accuracy.
"""

import numpy as np


def quantize(w, per_row=False):
    """Returns (q, scale): q is int8 with w's shape; scale is a float, or (rows, 1) if per_row."""
    if per_row:
        peak = np.max(np.abs(w), axis=-1, keepdims=True)
        scale = np.where(peak > 0, peak / 127, 1.0).astype(np.float32)
    else:
        peak = float(np.max(np.abs(w))) if w.size else 0.0
        scale = peak / 127 if peak > 0 else 1.0         # all-zero array: avoid dividing by 0
    return np.round(w / scale).astype(np.int8), scale


def dequantize(q, scale):
    return (q * scale).astype(np.float32)


def quantize_params(params, per_row=False):
    """Same tree, with every 2-D array replaced by its (q, scale) tuple."""
    if isinstance(params, dict):
        return {key: quantize_params(value, per_row) for key, value in params.items()}
    if isinstance(params, list):
        return [quantize_params(value, per_row) for value in params]
    return quantize(params, per_row) if params.ndim == 2 else params


def dequantize_params(qparams):
    """The reverse: every (q, scale) tuple becomes a float32 array again."""
    if isinstance(qparams, dict):
        return {key: dequantize_params(value) for key, value in qparams.items()}
    if isinstance(qparams, list):
        return [dequantize_params(value) for value in qparams]
    if isinstance(qparams, tuple):
        return dequantize(*qparams)
    return qparams


def nbytes(tree):
    """Total bytes of every array in a params tree or a quantized tree."""
    if isinstance(tree, dict):
        return sum(nbytes(value) for value in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(nbytes(value) for value in tree)
    return tree.nbytes if isinstance(tree, np.ndarray) else 0
