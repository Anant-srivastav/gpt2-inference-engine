"""
Downloads the real GPT-2 (124M) files into weights/.

    python3 scripts/download.py

Files (about 550 MB in total), from https://huggingface.co/openai-community/gpt2 :
    vocab.json          token string -> id
    merges.txt          BPE merges, best priority first
    model.safetensors   the weights
"""

import os
import sys
import urllib.request

BASE = "https://huggingface.co/openai-community/gpt2/resolve/main/"
FILES = ["vocab.json", "merges.txt", "model.safetensors"]
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights")


def _progress(blocks, block_size, total):
    done = blocks * block_size
    if total > 0:
        pct = min(100, done * 100 // total)
        sys.stdout.write(f"\r    {pct:3d}%  {done / 1e6:7.1f} / {total / 1e6:.1f} MB")
    else:
        sys.stdout.write(f"\r    {done / 1e6:7.1f} MB")
    sys.stdout.flush()


def main():
    os.makedirs(DEST, exist_ok=True)
    for name in FILES:
        target = os.path.join(DEST, name)
        if os.path.exists(target):
            print(f"{name}: already there, skipping")
            continue
        print(f"{name}: downloading")
        partial = target + ".part"
        urllib.request.urlretrieve(BASE + name, partial, _progress)
        os.replace(partial, target)
        print()
    print(f"Done. Files are in {os.path.normpath(DEST)}")


if __name__ == "__main__":
    main()
