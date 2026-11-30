# GPT-2 Inference Engine From Scratch

Runs the real, pretrained GPT-2 (124M) using only NumPy: no PyTorch, no `transformers`,
no `safetensors` library. The tokenizer, the weight-file parser, the transformer, the
sampling, a KV cache and 8-bit quantization are all written by hand.

```text
$ python3 run.py "Alan Turing theorized that computers would one day become"
Alan Turing theorized that computers would one day become the most powerful machines on the planet.

The computer is a machine that can perform complex calculations, and it can perform these
calculations in a way that is very similar to the human brain.

[40 tokens in 0.26s = 151.9 tokens/s]
```

## Results

All numbers were measured on an Apple M4 Pro (CPU only), with NumPy 2.3 and Python 3.13.

**Correctness.** The engine was checked against Hugging Face `transformers`, running the same weights.

| Check | Result |
|---|---|
| Largest logit difference from Hugging Face | 6.6e-4 (logits are of order 100) |
| Same top-1 prediction at every position | Yes, on all 3 test prompts |
| Tokenizer output equal to Hugging Face | Yes, on 5 texts including emoji, accents and odd whitespace |
| Test suite | 112 tests pass |

**Speed: KV cache.** Generating 200 tokens from a 12-token prompt with greedy decoding.

| | Total time | Tokens/s | Time for the last tokens |
|---|---|---|---|
| No cache | 10.44 s | 19.2 | 90.6 ms each |
| KV cache | 1.26 s | 159.0 | 6.4 ms each |
| Speedup | **8.3x** | | **14.1x** |

Without the cache, each new token costs more than the one before, because the whole
sequence is recomputed. With the cache the cost stays flat.

![Time per token with and without the KV cache](assets/kv_cache.png)

**Size: 8-bit quantization.** Perplexity is measured on `data/sample.txt` (342 tokens); lower is better.

| Weights | Size | Smaller by | Perplexity | Change | Same top-1 as original |
|---|---|---|---|---|---|
| float32 (original) | 497.8 MB | 1.00x | 29.83 | | 100% |
| int8, one scale per array | 124.8 MB | 3.99x | 33.45 | +12.1% | 77.4% |
| int8, one scale per row | 125.3 MB | 3.97x | 32.73 | +9.7% | 82.1% |

The model becomes 4x smaller and loses about 10–12% in perplexity. Keeping one scale
per row instead of one per array recovers part of the loss for almost no extra space.

### Limits of these numbers

- **The quantization saving is in storage only.** The int8 weights are converted back to
  float32 before the forward pass, so memory use and speed at run time are unchanged.
- **Perplexity comes from one short text** (342 tokens), so treat the percentages as rough.
- **The timings are from single runs** on one machine and will differ elsewhere.
- **The quantization is the simplest possible scheme** (round to nearest, symmetric). Methods that
  calibrate on data would lose less.

## How to run it

```bash
pip install numpy regex matplotlib
```

```bash
python3 scripts/download.py
```

That fetches `vocab.json`, `merges.txt` and `model.safetensors` (about 550 MB) from
[Hugging Face](https://huggingface.co/openai-community/gpt2) into `weights/`.

```bash
python3 run.py "Once upon a time" -n 60 --temperature 0.8 --top-p 0.95 --seed 1
```

```bash
python3 -m unittest discover -s tests -v
```

```bash
python3 bench.py
```

```bash
python3 eval_quant.py
```

```bash
python3 compare_hf.py
```

`compare_hf.py` is the only script that needs `torch` and `transformers`. It builds the
reference model from the same weights file, so it downloads nothing.

## How it works, in 6 lines

1. Text is split into **tokens** (pieces of words). Each token is a number between 0 and 50256.
2. Each token number picks a row of a big table (the **embedding**), giving a vector of 768 numbers.
3. That list of vectors passes through **12 identical blocks**. Each block does two things:
   **attention** (every token looks at the tokens before it) and an **MLP** (each token is processed on its own).
4. At the end, each vector is turned into 50257 scores (**logits**): one score per possible next token.
5. To generate text: take the scores at the last position, pick a token, append it, and repeat.
6. Everything is matrix multiplies, additions, a softmax and two simple functions.

## Code map

| File | Lines | What it does |
|---|---|---|
| [gpt2/tokenizer.py](gpt2/tokenizer.py) | ~110 | Byte-pair encoding: text → ids and back |
| [gpt2/weights.py](gpt2/weights.py) | ~75 | Parses `.safetensors` by hand and builds the parameter tree |
| [gpt2/model.py](gpt2/model.py) | ~90 | The forward pass: layer norm, attention, MLP, blocks |
| [gpt2/generate.py](gpt2/generate.py) | ~60 | Greedy, temperature, top-k and top-p sampling |
| [gpt2/cache.py](gpt2/cache.py) | ~50 | Forward pass that reuses saved keys and values |
| [gpt2/quantize.py](gpt2/quantize.py) | ~55 | int8 quantization, per array or per row |
| [run.py](run.py) | | Command-line text generation |
| [bench.py](bench.py) | | KV cache benchmark and plot |
| [eval_quant.py](eval_quant.py) | | Size and perplexity before and after quantization |
| [compare_hf.py](compare_hf.py) | | Logit and tokenizer comparison with Hugging Face |

### The parameter tree

`weights.py` turns flat file names such as `h.3.attn.c_attn.weight` into this tree, which every other module uses:

```text
params = {
    "wte": array (n_vocab, n_embd),          # token embedding table
    "wpe": array (n_ctx, n_embd),            # position embedding table
    "blocks": [                              # one dict per layer
        {
            "ln_1": {"g": ..., "b": ...},
            "attn": {"c_attn": {"w": ..., "b": ...}, "c_proj": {"w": ..., "b": ...}},
            "ln_2": {"g": ..., "b": ...},
            "mlp":  {"c_fc":  {"w": ..., "b": ...}, "c_proj": {"w": ..., "b": ...}},
        },
        ...
    ],
    "ln_f": {"g": ..., "b": ...},
}
```

### The key formulas

- **GELU:** `0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))`. GPT-2 uses this tanh version, not the exact one.
- **Layer norm:** over the last axis, `(x − mean) / sqrt(variance + 1e-5)`, then `· g + b`.
- **Attention:** `softmax(q @ kᵀ / sqrt(d) + mask) @ v`. The mask holds `-1e10` wherever a token would look at a later token.
- **Block:** `x = x + attention(layer_norm(x))`, then `x = x + mlp(layer_norm(x))`.
- **Output:** `layer_norm(x) @ wteᵀ`. The embedding table is reused as the output layer.
- **KV cache:** each layer saves the `k` and `v` of every token seen. A new token computes only its own `q`, `k`, `v` and attends over the saved ones.
- **Quantization:** `scale = max|w| / 127`, `q = round(w / scale)` as int8, and back with `q · scale`. The error per weight is at most `scale / 2`.

## Tests

The suite has 112 tests. 103 use a tiny fake model (2 layers, 8 numbers per token) with a
fixed weight pattern, so they run in under a second with no download. The other 9, in
[tests/test_real_gpt2.py](tests/test_real_gpt2.py), run the real model and are skipped until the weights exist.

Some tests exist to catch one specific mistake:

| Test | The mistake it catches |
|---|---|
| `test_round_trip_unicode` | Working with characters instead of UTF-8 bytes |
| `test_overlapping_pairs_left_to_right` | Merging overlapping pairs in the wrong order in BPE |
| `test_several_tensors_use_offsets` | Reading offsets from the start of the file, not the end of the header |
| `test_gelu` | Using the exact GELU where GPT-2 uses the tanh version |
| `test_causal` | A missing or misplaced attention mask |
| `test_one_token_at_a_time_from_the_start` | Position embeddings that restart at 0 with the cache |
| `test_all_zeros` | Dividing by zero when quantizing an all-zero array |

## What I learned

See [LOG.md](LOG.md) for the bugs hit while building this and what caused each one.
The most instructive one: a single `np.sqrt` in `gelu` returned a float64 scalar, which
silently turned every activation after it into float64 and made generation 17x slower
without changing any result.

## Study guide: rebuild it yourself

The project was designed as 15 milestones. To learn the material properly, delete the
body of a function and make its tests pass again, in this order.

| Phase | Milestones | Tests |
|---|---|---|
| 1. Tokenizer | M1 BPE by hand on paper; M2 `bpe`; M3 `encode`, `decode`, `from_files` | `TestBPE`, `TestEncodeDecode` |
| 2. Weights | M4 `load_safetensors`; M5 `build_params` | `TestSafetensors`, `TestBuildParams` |
| 3. Model | M6 `gelu`, `softmax`, `layer_norm`, `linear`; M7 `attention` and `causal_mask`, by hand first; M8 `mha`; M9 `ffn`, `transformer_block`, `gpt2` | `TestBuildingBlocks`, `TestAttention`, `TestMHA`, `TestBlock`, `TestGPT2` |
| 4. Generation | M10 `generate`; M11 `top_k_filter`, `top_p_filter`, `sample` | `TestGenerate`, `TestFilters`, `TestSample` |
| 5. Speed | M12 `gpt2_cached`; M13 `bench.py` | `TestCache` |
| 6. Quantization | M14 `quantize`, `dequantize`; M15 whole-model quantization and `eval_quant.py` | `TestQuantize`, `TestQuantizeParams` |
| 7. Check | Compare with Hugging Face | `compare_hf.py` |

Two paper exercises are worth doing before reading the code:

- **BPE (M1):** with merges `(l, l)`, `(h, e)`, `(he, ll)` in that priority order, split `h e l l o`. You should get `hell o`.
- **Attention (M7):** with `q = k = [[1, 0], [0, 1]]` and `v = [[1, 2], [3, 4]]`, compute the output by hand, first with no mask and then with the causal mask. With the mask, row 0 must be exactly `v[0]`.
