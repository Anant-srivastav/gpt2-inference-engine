"""
Tests for generation and sampling (M10, M11). Run:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from gpt2.generate import generate, sample, top_k_filter, top_p_filter  # noqa: E402
from gpt2.model import gpt2  # noqa: E402
from helpers import TINY, tiny_params  # noqa: E402

H = TINY['n_head']
PROBS = np.array([0.5, 0.3, 0.15, 0.05])
LOGITS = np.log(PROBS)          # softmax(LOGITS) == PROBS


def frequencies(n_draws=4000, seed=0, **kwargs):
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(LOGITS))
    for _ in range(n_draws):
        counts[sample(LOGITS, rng, **kwargs)] += 1
    return counts / n_draws


class TestGenerate(unittest.TestCase):         # M10
    def test_greedy(self):
        p = tiny_params()
        self.assertEqual(generate([1, 5, 3], p, H, 11), [2, 5, 5, 2, 5, 2, 2, 5, 2, 2, 5])
        self.assertEqual(generate([9, 2, 2, 4, 10], p, H, 11), [2, 4, 2, 2, 4, 2, 9, 2, 2, 2, 2])

    def test_returns_only_new_plain_ints(self):
        out = generate([7, 7], tiny_params(), H, 5)
        self.assertIsInstance(out, list)
        self.assertEqual(len(out), 5)
        self.assertTrue(all(type(i) is int for i in out))

    def test_matches_a_manual_loop(self):
        p = tiny_params()
        ids = [7, 7]
        for _ in range(6):
            ids.append(int(np.argmax(gpt2(ids, p, H)[-1])))
        self.assertEqual(generate([7, 7], p, H, 6), ids[2:])

    def test_prompt_is_not_modified(self):
        prompt = [1, 5, 3]
        generate(prompt, tiny_params(), H, 4)
        self.assertEqual(prompt, [1, 5, 3])

    def test_zero_new_tokens(self):
        self.assertEqual(generate([1, 5, 3], tiny_params(), H, 0), [])

    def test_fills_the_context_exactly(self):
        out = generate([1, 5, 3], tiny_params(), H, TINY['n_ctx'] - 3)
        self.assertEqual(len(out), TINY['n_ctx'] - 3)

    def test_too_long_raises(self):
        with self.assertRaises(ValueError):
            generate([1, 5, 3], tiny_params(), H, TINY['n_ctx'] - 2)


class TestFilters(unittest.TestCase):          # M11
    def test_top_k(self):
        out = top_k_filter(np.array([1.0, 5.0, 3.0, 4.0, 2.0]), 2)
        np.testing.assert_array_equal(out, [-np.inf, 5.0, -np.inf, 4.0, -np.inf])

    def test_top_k_all(self):
        x = np.array([1.0, 5.0, 3.0])
        np.testing.assert_array_equal(top_k_filter(x, 3), x)

    def test_top_k_does_not_change_its_input(self):
        x = np.array([1.0, 5.0, 3.0, 4.0, 2.0])
        top_k_filter(x, 2)
        np.testing.assert_array_equal(x, [1.0, 5.0, 3.0, 4.0, 2.0])

    def test_top_p(self):
        # Probabilities are 0.5, 0.3, 0.15, 0.05.
        keep = lambda p: list(np.isfinite(top_p_filter(LOGITS, p)))   # noqa: E731
        self.assertEqual(keep(0.4), [True, False, False, False])       # 0.5 alone reaches 0.4
        self.assertEqual(keep(0.6), [True, True, False, False])        # needs 0.5 + 0.3
        self.assertEqual(keep(0.9), [True, True, True, False])         # needs 0.5 + 0.3 + 0.15
        self.assertEqual(keep(0.99), [True, True, True, True])

    def test_top_p_keeps_original_scores(self):
        out = top_p_filter(LOGITS, 0.6)
        np.testing.assert_allclose(out[:2], LOGITS[:2])

    def test_top_p_unsorted_input(self):
        logits = np.log(np.array([0.05, 0.5, 0.15, 0.3]))
        self.assertEqual(list(np.isfinite(top_p_filter(logits, 0.6))), [False, True, False, True])

    def test_top_p_does_not_change_its_input(self):
        x = LOGITS.copy()
        top_p_filter(x, 0.6)
        np.testing.assert_array_equal(x, LOGITS)


class TestSample(unittest.TestCase):           # M11
    def test_temperature_zero_is_argmax(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            self.assertEqual(sample(np.array([0.1, 2.0, -1.0, 1.9]), rng, temperature=0), 1)

    def test_returns_plain_int(self):
        self.assertIs(type(sample(LOGITS, np.random.default_rng(0))), int)
        self.assertIs(type(sample(LOGITS, np.random.default_rng(0), temperature=0)), int)

    def test_follows_the_distribution(self):
        np.testing.assert_allclose(frequencies(), PROBS, atol=0.04)

    def test_low_temperature_sharpens(self):
        self.assertGreater(frequencies(temperature=0.1)[0], 0.97)

    def test_high_temperature_flattens(self):
        np.testing.assert_allclose(frequencies(temperature=100.0), [0.25] * 4, atol=0.04)

    def test_top_k_one_is_greedy(self):
        np.testing.assert_array_equal(frequencies(n_draws=200, top_k=1), [1.0, 0.0, 0.0, 0.0])

    def test_top_k_two(self):
        freq = frequencies(top_k=2)
        np.testing.assert_allclose(freq, [0.625, 0.375, 0.0, 0.0], atol=0.04)   # 0.5 and 0.3, rescaled
        self.assertEqual(freq[2] + freq[3], 0.0)

    def test_top_p(self):
        freq = frequencies(top_p=0.9)
        self.assertEqual(freq[3], 0.0)
        np.testing.assert_allclose(freq[:3], PROBS[:3] / 0.95, atol=0.04)

    def test_same_seed_same_tokens(self):
        p = tiny_params()
        a = generate([1, 5, 3], p, H, 10, rng=np.random.default_rng(42), temperature=1.0)
        b = generate([1, 5, 3], p, H, 10, rng=np.random.default_rng(42), temperature=1.0)
        self.assertEqual(a, b)

    def test_sampling_differs_from_greedy_sometimes(self):
        p = tiny_params()
        greedy = generate([1, 5, 3], p, H, 12)
        runs = [generate([1, 5, 3], p, H, 12, rng=np.random.default_rng(s), temperature=2.0) for s in range(5)]
        self.assertTrue(any(r != greedy for r in runs))

    def test_generate_with_top_k_one_is_greedy(self):
        p = tiny_params()
        out = generate([1, 5, 3], p, H, 8, rng=np.random.default_rng(0), temperature=1.0, top_k=1)
        self.assertEqual(out, generate([1, 5, 3], p, H, 8))


if __name__ == '__main__':
    unittest.main()
