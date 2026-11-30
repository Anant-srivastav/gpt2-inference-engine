# Bug log

Problems hit while building this project, and what caused each one.

## 1. Generation was 17x slower than it should be, with correct output

- **Symptom:** with the KV cache on, each token took about 103 ms. Every test passed.
- **Cause:** `gelu` used `np.sqrt(2 / np.pi)`. That returns a NumPy float64 *scalar*, not a
  Python float. Under NumPy 2's promotion rules a float64 scalar times a float32 array
  gives a float64 array. From the first MLP onward every activation was float64, so each
  matrix multiply against the float32 weights had to convert the weights first, including
  the 50257 x 768 embedding table at the output.
- **How it was found:** timing each piece separately showed every piece was fast, yet a
  full step was slow. Printing the dtype of `gelu`'s output showed `float64`.
- **Fix:** `math.sqrt(2 / math.pi)`, which is a plain Python float and leaves float32 alone.
  A cached step dropped from 103 ms to 6 ms.
- **Lesson:** check the dtype of the output, not only the values. A wrong dtype is invisible to tests that compare numbers.

## 2. A test expected the wrong number

- **Symptom:** the attention test for 1 query and 3 keys failed against a correct implementation: got `2.0`, expected `2.1217885`.
- **Cause:** the expected value was worked out by hand and was wrong. With values `[1, 2, 3]` and
  attention weights that are symmetric around the middle key, the answer is exactly 2.
- **Fix:** changed the values to `[1, 2, 4]` so the case is not symmetric, and took the expected number from a verified implementation.
- **Lesson:** a symmetric test case can pass for the wrong reason. Pick inputs where a mistake changes the answer.

## 3. The first tiny test model could not detect bugs

- **Symptom:** the fake model used in the tests generated token 8 for every prompt, and its logits were almost identical at every position.
- **Cause:** its weights were filled with a smooth `sin` pattern, which makes every matrix nearly rank 1. Such a model ignores its input, so a
  broken mask or missing position embedding would barely change the output.
- **Fix:** filled the weights with a fixed integer scramble (a multiplicative hash). It is still identical on every machine, but the model now reacts to its input.
- **Lesson:** before trusting a test fixture, check that it is sensitive to the thing being tested.

## 4. Tiny model falls apart under quantization

- **Symptom:** after 8-bit quantization the tiny model's logits moved by up to 1.3 and its top prediction changed.
- **Cause:** with 8-dimensional vectors and large weights, small rounding errors are amplified by layer norm across layers. This says nothing about the real model.
- **Fix:** the tiny-model tests check the per-weight error bound (`scale / 2`) and the structure of the result. Quality is measured on the real model in `eval_quant.py`.

## 5. Hugging Face tokenizer silently returned nothing

- **Symptom:** `compare_hf.py` reported a tokenizer mismatch on every text.
- **Cause:** not a bug in this project. `GPT2Tokenizer(vocab_file=..., merges_file=...)` no longer loads files in transformers 5;
  it built an empty tokenizer with 1 token, and `encode` returned `[]`.
- **Fix:** pass the vocabulary and merges directly: `GPT2Tokenizer(vocab=..., merges=...)`. The comparison now also checks that the reference output is not empty.
- **Lesson:** when two implementations disagree, look at both outputs before assuming which one is wrong.
