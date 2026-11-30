"""
Tests against the REAL GPT-2 (end of M9 onward). Skipped until the weights exist:

    python3 scripts/download.py

Run:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

WEIGHTS = os.path.join(os.path.dirname(__file__), '..', 'weights')
VOCAB = os.path.join(WEIGHTS, 'vocab.json')
MERGES = os.path.join(WEIGHTS, 'merges.txt')
MODEL = os.path.join(WEIGHTS, 'model.safetensors')
HAVE_TOKENIZER = os.path.exists(VOCAB) and os.path.exists(MERGES)
HAVE_MODEL = HAVE_TOKENIZER and os.path.exists(MODEL)
N_HEAD = 12

PROMPT = 'Alan Turing theorized that computers would one day become'
CONTINUATION = ' the most powerful machines on the planet.'

_cache = {}


def tokenizer():
    if 'tok' not in _cache:
        from gpt2.tokenizer import Tokenizer
        _cache['tok'] = Tokenizer.from_files(VOCAB, MERGES)
    return _cache['tok']


def params():
    if 'params' not in _cache:
        from gpt2.weights import build_params, load_safetensors
        _cache['params'] = build_params(load_safetensors(MODEL))
    return _cache['params']


@unittest.skipUnless(HAVE_TOKENIZER, 'run scripts/download.py first')
class TestRealTokenizer(unittest.TestCase):    # M3
    def test_vocab_size(self):
        self.assertEqual(len(tokenizer().vocab), 50257)

    def test_known_ids(self):
        self.assertEqual(tokenizer().encode('Hello, world!'), [15496, 11, 995, 0])

    def test_round_trip(self):
        tok = tokenizer()
        for text in [PROMPT, "It's 9 o'clock.\n\nNew paragraph.", 'naïve café 🙂', '   leading and trailing   ']:
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_end_of_text_token_exists(self):
        self.assertEqual(tokenizer().vocab['<|endoftext|>'], 50256)


@unittest.skipUnless(HAVE_MODEL, 'run scripts/download.py first')
class TestRealModel(unittest.TestCase):        # M5, M9
    def test_shapes(self):
        p = params()
        self.assertEqual(p['wte'].shape, (50257, 768))
        self.assertEqual(p['wpe'].shape, (1024, 768))
        self.assertEqual(len(p['blocks']), 12)
        self.assertEqual(p['blocks'][0]['attn']['c_attn']['w'].shape, (768, 2304))
        self.assertEqual(p['blocks'][11]['mlp']['c_fc']['w'].shape, (768, 3072))
        self.assertEqual(p['ln_f']['g'].shape, (768,))

    def test_logits_shape(self):
        from gpt2.model import gpt2
        ids = tokenizer().encode(PROMPT)
        self.assertEqual(gpt2(ids, params(), N_HEAD).shape, (len(ids), 50257))

    def test_greedy_continuation(self):        # M10: the moment it all works
        from gpt2.generate import generate
        tok = tokenizer()
        out = generate(tok.encode(PROMPT), params(), N_HEAD, 8)
        self.assertEqual(tok.decode(out), CONTINUATION)


@unittest.skipUnless(HAVE_MODEL, 'run scripts/download.py first')
class TestRealSpeedAndSize(unittest.TestCase):  # M12, M15
    def test_cache_gives_the_same_text(self):
        from gpt2.generate import generate
        tok = tokenizer()
        out = generate(tok.encode(PROMPT), params(), N_HEAD, 8, use_cache=True)
        self.assertEqual(tok.decode(out), CONTINUATION)

    def test_quantized_model_is_about_a_quarter_of_the_size(self):
        from gpt2.quantize import nbytes, quantize_params
        p = params()
        ratio = nbytes(quantize_params(p)) / nbytes(p)
        self.assertLess(ratio, 0.26)
        self.assertGreater(ratio, 0.24)


if __name__ == '__main__':
    unittest.main()
