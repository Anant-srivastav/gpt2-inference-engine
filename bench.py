"""
Measures what the KV cache buys: time per generated token, with and without it.

    python3 bench.py            # 200 tokens, writes assets/kv_cache.png

Greedy decoding is used for both runs, so they generate the same tokens and the only
difference is the caching.
"""

import argparse
import os
import time

import numpy as np

from gpt2.cache import gpt2_cached
from gpt2.model import gpt2
from gpt2.weights import load_gpt2

HERE = os.path.dirname(os.path.abspath(__file__))
N_HEAD = 12
PROMPT = "The history of computing began long before the first electronic machines."


def timed_generation(ids, params, n_new, use_cache):
    """Returns (generated ids, seconds spent on each new token)."""
    ids, times = list(ids), []
    cache, unseen = None, list(ids)
    for _ in range(n_new):
        start = time.perf_counter()
        if use_cache:
            logits, cache = gpt2_cached(unseen, params, N_HEAD, cache)
        else:
            logits = gpt2(ids, params, N_HEAD)
        next_id = int(np.argmax(logits[-1]))
        times.append(time.perf_counter() - start)
        ids.append(next_id)
        unseen = [next_id]
    return ids[-n_new:], np.array(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--n-tokens", type=int, default=200)
    args = ap.parse_args()

    tokenizer, params = load_gpt2(os.path.join(HERE, "weights"))
    prompt_ids = tokenizer.encode(PROMPT)
    timed_generation(prompt_ids, params, 3, True)       # warm-up, not measured

    out_plain, t_plain = timed_generation(prompt_ids, params, args.n_tokens, use_cache=False)
    out_cache, t_cache = timed_generation(prompt_ids, params, args.n_tokens, use_cache=True)
    assert out_plain == out_cache, "cached and uncached runs generated different tokens"

    n = args.n_tokens
    print(f"prompt: {len(prompt_ids)} tokens, generated: {n} tokens")
    print(f"{'':14}{'total s':>9}{'tokens/s':>10}{'first ms':>10}{'last ms':>9}")
    for name, t in (("no cache", t_plain), ("KV cache", t_cache)):
        print(f"{name:14}{t.sum():9.2f}{n / t.sum():10.1f}{t[0] * 1e3:10.1f}{t[-10:].mean() * 1e3:9.1f}")
    print(f"overall speedup: {t_plain.sum() / t_cache.sum():.1f}x")
    print(f"speedup on the last 10 tokens: {t_plain[-10:].mean() / t_cache[-10:].mean():.1f}x")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    position = len(prompt_ids) + np.arange(n)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(position, t_plain * 1e3, label="no cache", color="#c44e52", linewidth=1.5)
    ax.plot(position, t_cache * 1e3, label="KV cache", color="#4c72b0", linewidth=1.5)
    ax.set_xlabel("tokens in context")
    ax.set_ylabel("time for the next token (ms)")
    ax.set_title("GPT-2 (124M) in NumPy: cost of each new token")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    path = os.path.join(HERE, "assets", "kv_cache.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"plot saved to {os.path.relpath(path, HERE)}")


if __name__ == "__main__":
    main()
