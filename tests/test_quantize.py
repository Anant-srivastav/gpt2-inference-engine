"""
Tests for 8-bit quantization (M14, M15). Run:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from gpt2.model import gpt2  # noqa: E402
from gpt2.quantize import dequantize, dequantize_params, nbytes, quantize, quantize_params  # noqa: E402
from helpers import TINY, tiny_params  # noqa: E402

H = TINY['n_head']


def leaves(tree, path=''):
    """Yields (path, leaf) for every non-container item in a nested tree."""
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from leaves(value, f'{path}/{key}')
    elif isinstance(tree, list):
        for i, value in enumerate(tree):
            yield from leaves(value, f'{path}/{i}')
    else:
        yield path, tree


class TestQuantize(unittest.TestCase):         # M14
    def test_types_and_shape(self):
        w = np.linspace(-1, 1, 12).reshape(3, 4)
        q, scale = quantize(w)
        self.assertEqual(q.dtype, np.int8)
        self.assertEqual(q.shape, w.shape)
        self.assertIsInstance(scale, float)

    def test_by_hand(self):
        # max |w| is 2.54, so scale = 0.02 and each value is divided by 0.02 and rounded.
        w = np.array([[2.54, -2.54, 0.0], [0.5, -1.27, 0.03]])
        q, scale = quantize(w)
        self.assertAlmostEqual(scale, 0.02, places=12)
        np.testing.assert_array_equal(q, [[127, -127, 0], [25, -64, 2]])

    def test_uses_the_full_range(self):
        w = np.array([[-3.0, 1.0], [0.5, 2.0]])
        q, _ = quantize(w)
        self.assertEqual(int(np.abs(q).max()), 127)
        self.assertGreaterEqual(int(q.min()), -127)

    def test_dequantize(self):
        out = dequantize(np.array([[127, -127], [0, 64]], dtype=np.int8), 0.02)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, [[2.54, -2.54], [0.0, 1.28]], atol=1e-6)

    def test_error_is_at_most_half_a_step(self):
        w = tiny_params()['wte']
        q, scale = quantize(w)
        error = np.abs(dequantize(q, scale) - w)
        self.assertLessEqual(float(error.max()), scale / 2 + 1e-6)
        self.assertGreater(float(error.max()), 0.0)        # it is lossy; exact would be suspicious

    def test_all_zeros(self):
        q, scale = quantize(np.zeros((2, 3)))
        self.assertTrue(np.isfinite(scale))
        self.assertGreater(scale, 0.0)
        np.testing.assert_array_equal(q, np.zeros((2, 3)))
        np.testing.assert_array_equal(dequantize(q, scale), np.zeros((2, 3)))

    def test_does_not_change_its_input(self):
        w = np.array([[1.0, -2.0], [0.5, 0.25]])
        before = w.copy()
        quantize(w)
        np.testing.assert_array_equal(w, before)


class TestQuantizeParams(unittest.TestCase):   # M15
    def setUp(self):
        self.p = tiny_params()
        self.qp = quantize_params(self.p)

    def test_same_structure(self):
        self.assertEqual([path for path, _ in leaves(self.qp)], [path for path, _ in leaves(self.p)])

    def test_2d_arrays_become_int8_and_1d_stay(self):
        original = dict(leaves(self.p))
        for path, leaf in leaves(self.qp):
            if original[path].ndim == 2:
                self.assertIsInstance(leaf, tuple, path)
                q, scale = leaf
                self.assertEqual(q.dtype, np.int8, path)
                self.assertEqual(q.shape, original[path].shape, path)
            else:
                self.assertIsInstance(leaf, np.ndarray, path)
                np.testing.assert_array_equal(leaf, original[path])

    def test_original_is_untouched(self):
        fresh = tiny_params()
        for (path, a), (_, b) in zip(leaves(self.p), leaves(fresh)):
            np.testing.assert_array_equal(a, b, err_msg=path)

    def test_nbytes(self):
        # The tiny model is float64: 1976 numbers * 8 bytes.
        self.assertEqual(nbytes(self.p), 15808)
        # 2-D arrays shrink from 8 bytes to 1 byte per number; 1-D arrays are unchanged.
        self.assertEqual(nbytes(self.qp), 3544)

    def test_dequantize_params(self):
        dp = dequantize_params(self.qp)
        original = dict(leaves(self.p))
        quantized = dict(leaves(self.qp))
        self.assertEqual(list(dict(leaves(dp))), list(original))
        for path, leaf in leaves(dp):
            self.assertIsInstance(leaf, np.ndarray, path)
            self.assertEqual(leaf.shape, original[path].shape, path)
            if original[path].ndim == 2:
                scale = quantized[path][1]
                self.assertLessEqual(float(np.abs(leaf - original[path]).max()), scale / 2 + 1e-6, path)
            else:
                np.testing.assert_array_equal(leaf, original[path])

    def test_model_still_runs(self):
        # The tiny model is too small to survive quantization gracefully, so this only
        # checks that the result is usable. Quality is measured on the real model (README, M15).
        logits = gpt2([1, 5, 3, 7], dequantize_params(self.qp), H)
        self.assertEqual(logits.shape, (4, TINY['n_vocab']))
        self.assertTrue(np.all(np.isfinite(logits)))
        self.assertFalse(np.array_equal(logits, gpt2([1, 5, 3, 7], self.p, H)))


if __name__ == '__main__':
    unittest.main()
