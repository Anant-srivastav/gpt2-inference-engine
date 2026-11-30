"""
Tests for the weight loader (M4, M5). Run:  python3 -m unittest discover -s tests -v
The tests write a small .safetensors file themselves, so no download is needed.
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from gpt2.weights import build_params, load_safetensors  # noqa: E402
from helpers import TINY, tiny_params, to_flat_names, trees_allclose, write_safetensors  # noqa: E402


class TestSafetensors(unittest.TestCase):      # M4
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, 'tiny.safetensors')

    def tearDown(self):
        self.dir.cleanup()

    def test_one_tensor(self):
        a = np.arange(6, dtype=np.float32).reshape(2, 3)
        write_safetensors(self.path, {'a': a})
        out = load_safetensors(self.path)
        self.assertEqual(list(out), ['a'])
        self.assertEqual(out['a'].shape, (2, 3))
        self.assertEqual(out['a'].dtype, np.float32)
        np.testing.assert_array_equal(out['a'], a)

    def test_several_tensors_use_offsets(self):
        # Catches reading every tensor from offset 0.
        tensors = {
            'first': np.arange(4, dtype=np.float32),
            'second': np.arange(100, 112, dtype=np.float32).reshape(3, 4),
            'third': np.array([[-1.5]], dtype=np.float32),
        }
        write_safetensors(self.path, tensors)
        out = load_safetensors(self.path)
        self.assertEqual(set(out), set(tensors))
        for name, arr in tensors.items():
            self.assertEqual(out[name].shape, arr.shape)
            np.testing.assert_array_equal(out[name], arr)

    def test_metadata_is_skipped(self):
        write_safetensors(self.path, {'a': np.ones(3, dtype=np.float32)}, metadata={'format': 'pt'})
        out = load_safetensors(self.path)
        self.assertEqual(list(out), ['a'])

    def test_float64(self):
        a = np.array([0.1, 0.2, 0.3], dtype=np.float64)
        write_safetensors(self.path, {'a': a})
        out = load_safetensors(self.path)
        self.assertEqual(out['a'].dtype, np.float64)
        np.testing.assert_array_equal(out['a'], a)

    def test_unknown_dtype_raises(self):
        write_safetensors(self.path, {'a': np.arange(3, dtype=np.int64)})
        with self.assertRaises(ValueError):
            load_safetensors(self.path)

    def test_arrays_are_writable(self):
        write_safetensors(self.path, {'a': np.zeros(3, dtype=np.float32)})
        out = load_safetensors(self.path)
        out['a'][0] = 1.0      # must not raise "assignment destination is read-only"


class TestBuildParams(unittest.TestCase):      # M5
    def test_tree_matches(self):
        expected = tiny_params()
        params = build_params(to_flat_names(expected))
        self.assertEqual(set(params), {'wte', 'wpe', 'blocks', 'ln_f'})
        self.assertTrue(trees_allclose(params, expected))

    def test_number_of_layers_comes_from_the_names(self):
        params = build_params(to_flat_names(tiny_params()))
        self.assertEqual(len(params['blocks']), TINY['n_layer'])

    def test_mask_copies_are_ignored(self):
        params = build_params(to_flat_names(tiny_params()))
        for block in params['blocks']:
            self.assertEqual(set(block), {'ln_1', 'attn', 'ln_2', 'mlp'})
            self.assertEqual(set(block['attn']), {'c_attn', 'c_proj'})

    def test_file_to_tree(self):
        # M4 and M5 together: write a file, load it, build the tree.
        expected = tiny_params()
        flat = {k: v.astype(np.float32) for k, v in to_flat_names(expected).items()}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'model.safetensors')
            write_safetensors(path, flat, metadata={'format': 'pt'})
            params = build_params(load_safetensors(path))
        self.assertTrue(trees_allclose(params, expected, atol=1e-6))
        self.assertEqual(params['wte'].shape, (TINY['n_vocab'], TINY['n_embd']))


if __name__ == '__main__':
    unittest.main()
