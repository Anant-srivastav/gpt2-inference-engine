"""
Tests for the tokenizer (M2, M3). Run:  python3 -m unittest discover -s tests -v
These use a small made-up vocabulary, so no download is needed.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from gpt2.tokenizer import Tokenizer, bytes_to_unicode  # noqa: E402

TOY_MERGES = [('l', 'l'), ('h', 'e'), ('he', 'll'), ('Ġ', 'w'), ('o', 'r'), ('Ġw', 'or'), ('hell', 'o')]


def toy_tokenizer(merges=TOY_MERGES):
    # ids 0..255 are the single bytes; each merge adds one new token after them.
    symbols = bytes_to_unicode()
    vocab = {symbols[b]: b for b in range(256)}
    for left, right in merges:
        vocab[left + right] = len(vocab)
    return Tokenizer(vocab, merges)


class TestBPE(unittest.TestCase):              # M2
    def test_paper_example(self):
        # The M1 hand exercise.
        tok = toy_tokenizer([('l', 'l'), ('h', 'e'), ('he', 'll')])
        self.assertEqual(tok.bpe('hello'), ['hell', 'o'])

    def test_no_merges_apply(self):
        tok = toy_tokenizer()
        self.assertEqual(tok.bpe('xyz'), ['x', 'y', 'z'])

    def test_single_symbol(self):
        tok = toy_tokenizer()
        self.assertEqual(tok.bpe('h'), ['h'])

    def test_priority_order_matters(self):
        # The same two merges in a different order give a different split.
        self.assertEqual(toy_tokenizer([('a', 'b'), ('b', 'c')]).bpe('abc'), ['ab', 'c'])
        self.assertEqual(toy_tokenizer([('b', 'c'), ('a', 'b')]).bpe('abc'), ['a', 'bc'])

    def test_merges_every_occurrence(self):
        tok = toy_tokenizer([('l', 'l')])
        self.assertEqual(tok.bpe('llall'), ['ll', 'a', 'll'])

    def test_overlapping_pairs_left_to_right(self):
        # 'lll' has the pair (l, l) twice, overlapping. Merge the left one, then move past it.
        tok = toy_tokenizer([('l', 'l')])
        self.assertEqual(tok.bpe('lll'), ['ll', 'l'])
        self.assertEqual(tok.bpe('llll'), ['ll', 'll'])

    def test_merges_build_on_merges(self):
        tok = toy_tokenizer([('l', 'l'), ('ll', 'll')])
        self.assertEqual(tok.bpe('llll'), ['llll'])
        self.assertEqual(tok.bpe('lllll'), ['llll', 'l'])

    def test_full_word(self):
        tok = toy_tokenizer()
        self.assertEqual(tok.bpe('hello'), ['hello'])
        self.assertEqual(tok.bpe('Ġworld'), ['Ġwor', 'l', 'd'])


class TestEncodeDecode(unittest.TestCase):     # M3
    def test_encode(self):
        tok = toy_tokenizer()
        # 'hello' is token 262, 'Ġwor' is 261, and 'l', 'd' are their byte values.
        self.assertEqual(tok.encode('hello world'), [262, 261, ord('l'), ord('d')])

    def test_encode_returns_plain_ints(self):
        ids = toy_tokenizer().encode('hello')
        self.assertIsInstance(ids, list)
        self.assertTrue(all(type(i) is int for i in ids))

    def test_space_is_its_own_byte(self):
        # A space is byte 32. Its stand-in symbol is 'Ġ', whose id in the toy vocab is 32.
        tok = toy_tokenizer()
        self.assertEqual(tok.encode(' x'), [32, ord('x')])

    def test_bpe_never_crosses_chunks(self):
        # 'he' + 'll' could merge, but "he ll" is two chunks: 'he' and ' ll'.
        tok = toy_tokenizer()
        self.assertEqual(tok.encode('he ll'), [tok.vocab['he'], 32, tok.vocab['ll']])

    def test_empty_string(self):
        tok = toy_tokenizer()
        self.assertEqual(tok.encode(''), [])
        self.assertEqual(tok.decode([]), '')

    def test_decode(self):
        tok = toy_tokenizer()
        self.assertEqual(tok.decode([262, 261, ord('l'), ord('d')]), 'hello world')

    def test_round_trip_ascii(self):
        tok = toy_tokenizer()
        for text in ['hello world', "it's 42!", '  two  spaces  ', 'line\nbreak\ttab', 'hellohello hell']:
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_round_trip_unicode(self):
        # Catches working with characters instead of UTF-8 bytes.
        tok = toy_tokenizer()
        for text in ['héllo wörld', 'नमस्ते', '日本語', 'hello 🙂 world']:
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_multibyte_characters_become_several_tokens(self):
        tok = toy_tokenizer()
        self.assertEqual(len(tok.encode('é')), 2)      # 2 bytes in UTF-8
        self.assertEqual(len(tok.encode('🙂')), 4)     # 4 bytes in UTF-8

    def test_decode_half_a_character_does_not_crash(self):
        # A model can emit the first byte of 'é' without the second.
        tok = toy_tokenizer()
        first_byte_only = tok.encode('é')[:1]
        self.assertEqual(tok.decode(first_byte_only), '�')


if __name__ == '__main__':
    unittest.main()
