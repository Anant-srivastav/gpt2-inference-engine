"""
Tests for the KV cache (M12). Run:  python3 -m unittest discover -s tests -v

The ground truth is your own uncached gpt2(): the cached version must give the same
numbers. So these only mean something once tests/test_model.py passes.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from gpt2.cache import gpt2_cached  # noqa: E402
from gpt2.generate import generate  # noqa: E402
from gpt2.model import gpt2  # noqa: E402
from helpers import TINY, tiny_params  # noqa: E402

H = TINY['n_head']
IDS = [1, 5, 3, 7, 2, 9, 0, 4, 4, 10]


def feed_in_chunks(params, chunks):
    """Feeds the chunks one after another and stacks the logits that come back."""
    cache, rows = None, []
    for chunk in chunks:
        logits, cache = gpt2_cached(chunk, params, H, cache)
        rows.append(logits)
    return np.vstack(rows)


class TestCache(unittest.TestCase):            # M12
    def setUp(self):
        self.p = tiny_params()
        self.full = gpt2(IDS, self.p, H)

    def test_all_at_once(self):
        # No cache yet: this is just the normal forward pass.
        logits, _ = gpt2_cached(IDS, self.p, H, None)
        self.assertEqual(logits.shape, self.full.shape)
        np.testing.assert_allclose(logits, self.full, atol=1e-9)

    def test_returns_only_the_new_rows(self):
        _, cache = gpt2_cached(IDS[:6], self.p, H, None)
        logits, _ = gpt2_cached(IDS[6:7], self.p, H, cache)
        self.assertEqual(logits.shape, (1, TINY['n_vocab']))

    def test_prompt_then_one_token_at_a_time(self):
        # This is exactly what generation does.
        chunks = [IDS[:4]] + [[i] for i in IDS[4:]]
        np.testing.assert_allclose(feed_in_chunks(self.p, chunks), self.full, atol=1e-9)

    def test_one_token_at_a_time_from_the_start(self):
        # Catches position embeddings that restart from 0.
        chunks = [[i] for i in IDS]
        np.testing.assert_allclose(feed_in_chunks(self.p, chunks), self.full, atol=1e-9)

    def test_uneven_chunks(self):
        # Catches a mask with the wrong shape when several new tokens arrive together.
        chunks = [IDS[:1], IDS[1:4], IDS[4:6], IDS[6:]]
        np.testing.assert_allclose(feed_in_chunks(self.p, chunks), self.full, atol=1e-9)

    def test_generate_with_cache_matches_without(self):
        for prompt in ([1, 5, 3], [9, 2, 2, 4, 10], [7]):
            self.assertEqual(generate(prompt, self.p, H, 10, use_cache=True),
                             generate(prompt, self.p, H, 10, use_cache=False))

    def test_generate_with_cache_and_sampling(self):
        a = generate([1, 5, 3], self.p, H, 10, rng=np.random.default_rng(7), temperature=1.0, use_cache=True)
        b = generate([1, 5, 3], self.p, H, 10, rng=np.random.default_rng(7), temperature=1.0, use_cache=False)
        self.assertEqual(a, b)

    def test_generate_with_cache_checks_length(self):
        with self.assertRaises(ValueError):
            generate([1, 5, 3], self.p, H, TINY['n_ctx'] - 2, use_cache=True)


if __name__ == '__main__':
    unittest.main()
