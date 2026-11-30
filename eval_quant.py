"""
Measures what 8-bit quantization costs: model size and perplexity, before and after.

    python3 eval_quant.py

Perplexity = exp(average of -log(probability given to the correct next token)).
Lower is better. It is measured on data/sample.txt.

Note: the quantized weights are turned back into float32 before the forward pass, so
this measures the saving in STORAGE and the loss in quality, not a runtime saving.
"""

import os

import numpy as np

from gpt2.model import gpt2
from gpt2.quantize import dequantize_params, nbytes, quantize_params
from gpt2.weights import load_gpt2

HERE = os.path.dirname(os.path.abspath(__file__))
N_HEAD = 12


def perplexity(ids, params):
    logits = gpt2(ids[:-1], params, N_HEAD).astype(np.float64)        # predict token i+1 from 0..i
    logits -= logits.max(axis=-1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    correct = log_probs[np.arange(len(ids) - 1), ids[1:]]
    return float(np.exp(-correct.mean()))


def main():
    tokenizer, params = load_gpt2(os.path.join(HERE, "weights"))
    with open(os.path.join(HERE, "data", "sample.txt"), encoding="utf-8") as f:
        ids = tokenizer.encode(f.read().strip())[:1024]
    print(f"evaluation text: {len(ids)} tokens\n")

    base_logits = gpt2(ids[:-1], params, N_HEAD)
    base_ppl, base_bytes = perplexity(ids, params), nbytes(params)
    rows = [("float32 (original)", base_bytes, base_ppl, 1.0)]
    for name, per_row in (("int8, one scale per array", False), ("int8, one scale per row", True)):
        qparams = quantize_params(params, per_row=per_row)
        restored = dequantize_params(qparams)
        agree = float((gpt2(ids[:-1], restored, N_HEAD).argmax(-1) == base_logits.argmax(-1)).mean())
        rows.append((name, nbytes(qparams), perplexity(ids, restored), agree))

    print(f"{'weights':28}{'size MB':>9}{'smaller':>9}{'perplexity':>12}{'change':>9}{'same top-1':>12}")
    for name, size, ppl, agree in rows:
        print(f"{name:28}{size / 1e6:9.1f}{base_bytes / size:8.2f}x{ppl:12.3f}"
              f"{(ppl / base_ppl - 1) * 100:+8.2f}%{agree * 100:11.1f}%")


if __name__ == "__main__":
    main()
