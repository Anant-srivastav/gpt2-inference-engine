"""
Checks this engine against Hugging Face transformers (needs: pip install torch transformers).

    python3 compare_hf.py

The reference model is built from the SAME weights file, loaded with this project's own
parser, so nothing else is downloaded.
"""

import os

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from gpt2.model import gpt2
from gpt2.tokenizer import Tokenizer
from gpt2.weights import build_params, load_safetensors

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")
TEXTS = [
    "Alan Turing theorized that computers would one day become",
    "The quick brown fox jumps over the lazy dog.",
    "naïve café 🙂 costs $4.50, doesn't it?\n\nNew paragraph.",
]


def main():
    tensors = load_safetensors(os.path.join(WEIGHTS, "model.safetensors"))
    params = build_params(tensors)
    tokenizer = Tokenizer.from_files(os.path.join(WEIGHTS, "vocab.json"), os.path.join(WEIGHTS, "merges.txt"))

    model = GPT2LMHeadModel(GPT2Config())                 # the defaults are GPT-2 124M
    state = {"transformer." + k: torch.from_numpy(v) for k, v in tensors.items() if not k.endswith(".attn.bias")}
    state["lm_head.weight"] = state["transformer.wte.weight"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all(k.endswith(".attn.bias") or k.endswith(".attn.masked_bias") for k in missing), (missing, unexpected)
    model.eval()

    worst = 0.0
    for text in TEXTS:
        ids = tokenizer.encode(text)
        mine = gpt2(ids, params, 12)
        with torch.no_grad():
            theirs = model(torch.tensor([ids])).logits[0].numpy()
        diff = float(np.abs(mine - theirs).max())
        worst = max(worst, diff)
        same = bool((mine.argmax(-1) == theirs.argmax(-1)).all())
        print(f"{len(ids):3d} tokens   max |logit difference| = {diff:.2e}   same top-1 everywhere: {same}")
    print(f"\nworst difference: {worst:.2e}  (logits are of order 100)")

    from transformers import GPT2Tokenizer
    hf_tok = GPT2Tokenizer(vocab=tokenizer.vocab, merges=list(tokenizer.ranks))
    with open(os.path.join(HERE, "data", "sample.txt"), encoding="utf-8") as f:
        texts = TEXTS + [f.read(), "  two  spaces\tand\ttabs  \n"]
    ok = all(len(hf_tok.encode(t)) > 0 and tokenizer.encode(t) == hf_tok.encode(t) for t in texts)
    print(f"tokenizer matches Hugging Face on {len(texts)} texts: {ok}")


if __name__ == "__main__":
    main()
