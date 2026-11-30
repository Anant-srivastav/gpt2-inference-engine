"""
Tests for the forward pass (M6 -> M9). Run:  python3 -m unittest discover -s tests -v
They use the tiny fake model from helpers.py, so no download is needed.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from gpt2.model import (attention, causal_mask, ffn, gelu, gpt2, layer_norm,  # noqa: E402
                        linear, mha, softmax, transformer_block)
from helpers import TINY, tiny_params  # noqa: E402

H = TINY['n_head']


def close(test, got, want, atol=1e-5):
    got, want = np.asarray(got), np.asarray(want)
    test.assertEqual(got.shape, want.shape)
    np.testing.assert_allclose(got, want, atol=atol, rtol=0)


def tiny_input():
    """Token + position vectors for the ids [1, 5, 3]: shape (3, 8)."""
    p = tiny_params()
    return p, p['wte'][[1, 5, 3]] + p['wpe'][:3]


class TestBuildingBlocks(unittest.TestCase):   # M6
    def test_gelu(self):
        # These are the values of the tanh version. The exact GELU gives 0.84134 at x = 1.
        x = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 3.0])
        close(self, gelu(x), [-0.04540231, -0.15880801, 0.0, 0.34571401, 0.84119199, 2.99636261], atol=1e-6)

    def test_gelu_keeps_shape(self):
        self.assertEqual(gelu(np.zeros((3, 4))).shape, (3, 4))

    def test_softmax_by_hand(self):
        close(self, softmax(np.array([1.0, 2.0, 3.0])), [0.09003057, 0.24472847, 0.66524096], atol=1e-7)

    def test_softmax_rows_sum_to_one(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0], [-5.0, 5.0, 0.0, 1.0]])
        out = softmax(x)
        self.assertEqual(out.shape, x.shape)
        close(self, out.sum(axis=-1), [1.0, 1.0, 1.0], atol=1e-12)
        close(self, out[1], [0.25, 0.25, 0.25, 0.25], atol=1e-12)

    def test_softmax_does_not_overflow(self):
        # exp(1000) is infinite. Subtract the max first.
        out = softmax(np.array([1000.0, 1000.0, 999.0]))
        self.assertTrue(np.all(np.isfinite(out)))
        close(self, out, [0.42231880, 0.42231880, 0.15536241], atol=1e-7)

    def test_softmax_with_minus_infinity(self):
        out = softmax(np.array([0.0, -np.inf, 0.0]))
        close(self, out, [0.5, 0.0, 0.5], atol=1e-12)

    def test_layer_norm_plain(self):
        # With g = 1 and b = 0 every row ends up with mean 0 and variance 1.
        x = np.array([[1.0, 2.0, 3.0, 6.0], [0.0, 0.0, 4.0, -4.0], [10.0, 10.5, 11.0, 9.0]])
        out = layer_norm(x, np.ones(4), np.zeros(4))
        close(self, out.mean(axis=-1), [0.0, 0.0, 0.0], atol=1e-9)
        close(self, out.var(axis=-1), [1.0, 1.0, 1.0], atol=1e-4)

    def test_layer_norm_gain_and_bias(self):
        x = np.array([[1.0, 2.0, 3.0, 6.0], [0.0, 0.0, 4.0, -4.0]])
        out = layer_norm(x, np.array([1.0, 2.0, 0.5, 1.0]), np.array([0.0, 1.0, -1.0, 0.0]))
        close(self, out, [[-1.06904344, -0.06904344, -1.0, 1.60356516],
                          [0.0, 1.0, -0.29289366, -1.41421268]], atol=1e-6)

    def test_layer_norm_constant_row(self):
        # Variance is 0 here. eps is what stops a division by zero.
        out = layer_norm(np.full((1, 4), 3.0), np.ones(4), np.zeros(4))
        close(self, out, np.zeros((1, 4)), atol=1e-9)

    def test_linear(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0], [0.0, -1.0]])          # (3, 2)
        w = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]])            # (2, 3): inputs first
        b = np.array([10.0, 20.0, 30.0])
        close(self, linear(x, w, b), [[11.0, 22.0, 30.0], [13.0, 24.0, 32.0], [10.0, 19.0, 31.0]])


class TestAttention(unittest.TestCase):        # M7
    def test_paper_example_no_mask(self):
        q = k = np.eye(2)
        v = np.array([[1.0, 2.0], [3.0, 4.0]])
        close(self, attention(q, k, v, np.zeros((2, 2))), [[1.6604769, 2.6604769], [2.3395231, 3.3395231]])

    def test_paper_example_causal(self):
        q = k = np.eye(2)
        v = np.array([[1.0, 2.0], [3.0, 4.0]])
        out = attention(q, k, v, causal_mask(2, 2))
        close(self, out, [[1.0, 2.0], [2.3395231, 3.3395231]])       # row 0 is exactly v[0]

    def test_different_number_of_queries_and_keys(self):
        # 1 query looking at 3 keys: you need this shape for the KV cache.
        q = np.array([[1.0, 0.0]])
        k = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        v = np.array([[1.0], [2.0], [4.0]])
        out = attention(q, k, v, np.zeros((1, 3)))
        close(self, out, [[2.4011121]])

    def test_causal_mask_square(self):
        m = causal_mask(3, 3)
        self.assertEqual(m.shape, (3, 3))
        allowed = m > -1.0
        np.testing.assert_array_equal(allowed, [[True, False, False], [True, True, False], [True, True, True]])
        self.assertTrue(np.all(m[allowed] == 0))
        self.assertTrue(np.all(m[~allowed] <= -1e9))

    def test_causal_mask_rectangular(self):
        # The queries are the LAST n_query of the n_key tokens.
        np.testing.assert_array_equal(causal_mask(1, 3) > -1.0, [[True, True, True]])
        np.testing.assert_array_equal(causal_mask(2, 3) > -1.0, [[True, True, False], [True, True, True]])


class TestMHA(unittest.TestCase):              # M8
    def test_shape(self):
        p, x = tiny_input()
        self.assertEqual(mha(x, **p['blocks'][0]['attn'], n_head=H).shape, x.shape)

    def test_values(self):
        p, x = tiny_input()
        out = mha(x, **p['blocks'][0]['attn'], n_head=H)
        close(self, out, [
            [-3.0050026, -1.9942224, -1.1076285, 1.1828188, 3.4795024, 0.6666554, -1.3899248, -0.5033309],
            [1.0367407, -1.5753259, -3.1912159, -1.2393799, 3.3094522, 4.9358290, -1.0603654, -2.6762554],
            [-1.9885100, -1.2975878, -0.8440842, 1.7451248, 1.1488012, 1.3350545, -0.6144667, -0.1609631],
        ])

    def test_first_token_only_sees_itself(self):
        # Row 0 can attend to nothing but token 0, so later tokens cannot affect it.
        p, x = tiny_input()
        attn = p['blocks'][0]['attn']
        alone = mha(x[:1], **attn, n_head=H)
        together = mha(x, **attn, n_head=H)
        close(self, together[0], alone[0], atol=1e-9)

    def test_number_of_heads_matters(self):
        # Splitting into 2 heads must give a different answer from 1 head (for rows after the first).
        p, x = tiny_input()
        attn = p['blocks'][0]['attn']
        self.assertFalse(np.allclose(mha(x, **attn, n_head=1)[2], mha(x, **attn, n_head=2)[2], atol=1e-3))


class TestBlock(unittest.TestCase):            # M9
    def test_ffn(self):
        p, x = tiny_input()
        out = ffn(x, **p['blocks'][0]['mlp'])
        close(self, out, [
            [-0.4227915, -0.8386021, -2.9665489, 1.0094215, 1.5383505, 1.3479245, 1.3683675, -1.3431661],
            [-0.1380728, -5.6846079, 6.8575094, -5.8944222, -3.4764349, 4.4045922, -5.7443011, 11.6535898],
            [-1.0798493, -3.9105510, 3.8387837, -1.2356734, -0.4713800, 1.5377089, -1.2739042, 3.1127375],
        ])

    def test_transformer_block(self):
        p, x = tiny_input()
        out = transformer_block(x, p['blocks'][0], H)
        close(self, out, [
            [0.3784221, -0.5130370, -3.3094152, 0.7971001, 2.6778680, 4.0129110, -2.6063245, -2.5605838],
            [4.5288597, -8.7151097, 1.7872694, -9.0436942, 3.4002464, 14.1002828, -6.8313501, 3.6535822],
            [3.1666805, -5.7652025, 4.5508136, -5.4027464, 1.3101893, 9.1948077, -3.2622424, 4.8751005],
        ])

    def test_block_does_not_change_its_input(self):
        p, x = tiny_input()
        before = x.copy()
        transformer_block(x, p['blocks'][0], H)
        np.testing.assert_array_equal(x, before)


class TestGPT2(unittest.TestCase):             # M9
    def test_shape(self):
        logits = gpt2([1, 5, 3, 7], tiny_params(), H)
        self.assertEqual(logits.shape, (4, TINY['n_vocab']))

    def test_values(self):
        logits = gpt2([1, 5, 3, 7], tiny_params(), H)
        close(self, logits[0], [1.2419843, 1.6956355, -5.3008288, 1.3665337, 0.8220915, -4.1999061,
                                3.3881040, 0.9466410, -0.6973281, 3.5126535, -0.0620458])
        close(self, logits[-1], [-2.2871988, -0.4607617, 3.6695391, -2.6190299, 0.2590314, 2.7858361,
                                 -1.0529883, -0.0727997, 0.1632380, -1.3848194, -1.4999833])
        self.assertAlmostEqual(float(logits.sum()), -10.5193637, places=4)

    def test_single_token(self):
        logits = gpt2([1], tiny_params(), H)
        self.assertEqual(logits.shape, (1, TINY['n_vocab']))
        close(self, logits[0], gpt2([1, 5, 3, 7], tiny_params(), H)[0], atol=1e-9)

    def test_causal(self):
        # Appending tokens must not change the scores of the tokens before them.
        p = tiny_params()
        full = gpt2([1, 5, 3, 7, 2, 9], p, H)
        for n in range(1, 6):
            close(self, full[:n], gpt2([1, 5, 3, 7, 2, 9][:n], p, H), atol=1e-9)

    def test_position_matters(self):
        # The same token at two positions must get different scores (catches a missing wpe).
        logits = gpt2([4, 4], tiny_params(), H)
        self.assertFalse(np.allclose(logits[0], logits[1], atol=1e-3))

    def test_order_matters(self):
        p = tiny_params()
        self.assertFalse(np.allclose(gpt2([1, 5, 3], p, H)[-1], gpt2([5, 1, 3], p, H)[-1], atol=1e-3))

    def test_full_context(self):
        ids = [i % TINY['n_vocab'] for i in range(TINY['n_ctx'])]
        logits = gpt2(ids, tiny_params(), H)
        self.assertEqual(logits.shape, (TINY['n_ctx'], TINY['n_vocab']))
        self.assertTrue(np.all(np.isfinite(logits)))


if __name__ == '__main__':
    unittest.main()
