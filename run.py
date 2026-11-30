"""
Continue a prompt with the real GPT-2.

    python3 run.py "Alan Turing theorized that computers would one day become"
    python3 run.py "Once upon a time" -n 60 --temperature 0.8 --top-p 0.95 --seed 1
"""

import argparse
import os
import time

import numpy as np

from gpt2.generate import generate
from gpt2.weights import load_gpt2

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
N_HEAD = 12


def main():
    ap = argparse.ArgumentParser(description="Generate text with a NumPy GPT-2.")
    ap.add_argument("prompt")
    ap.add_argument("-n", "--n-tokens", type=int, default=40, help="tokens to generate")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true", help="turn the KV cache off")
    args = ap.parse_args()

    tokenizer, params = load_gpt2(WEIGHTS)
    ids = tokenizer.encode(args.prompt)
    start = time.perf_counter()
    out = generate(ids, params, N_HEAD, args.n_tokens, rng=np.random.default_rng(args.seed),
                   temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                   use_cache=not args.no_cache)
    seconds = time.perf_counter() - start

    print(args.prompt + tokenizer.decode(out))
    print(f"\n[{args.n_tokens} tokens in {seconds:.2f}s = {args.n_tokens / seconds:.1f} tokens/s]")


if __name__ == "__main__":
    main()
