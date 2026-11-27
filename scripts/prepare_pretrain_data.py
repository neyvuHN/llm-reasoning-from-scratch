"""
Pre-tokenization Utility for TinyStories Pre-training Data (uint16 Binary Artifacts).

Pre-tokenizes slices into memory-mapped uint16 files:
- 200k stories (~40M tokens) -> ~80 MB file: train_0_200k.bin
- 300k stories (~60M tokens) -> ~120 MB file: train_200k_500k.bin
- Validation split (~1M tokens) -> ~2 MB file: val.bin

Eliminates 30 minutes of CPU tokenization on Kaggle per run and uses zero RAM when training via np.memmap.
"""

import argparse
import os
import sys
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.data.dataset import pack_text_stream_with_eos


def prepare_pretrain_binaries(
    tok_dir: str = "artifacts/tokenizer",
    out_dir: str = "artifacts/pretrain_cache",
    start_idx: int = 0,
    end_idx: int = 200000,
):
    os.makedirs(out_dir, exist_ok=True)
    tokenizer = ByteLevelBPETokenizer.load(tok_dir)
    print(f"Loaded tokenizer with vocab size: {len(tokenizer.vocab)}")

    from datasets import load_dataset
    print("Loading TinyStories from HuggingFace...")
    ts_train = load_dataset("roneneldan/TinyStories", split="train")
    ts_val = load_dataset("roneneldan/TinyStories", split="validation")

    slice_end = min(end_idx, len(ts_train))
    print(f"Packing training slice [{start_idx:,} : {slice_end:,}] ({slice_end - start_idx:,} stories)...")
    train_texts = [ts_train[i]["text"] for i in range(start_idx, slice_end)]
    train_tokens = pack_text_stream_with_eos(train_texts, tokenizer, add_eos=True)

    train_bin_path = os.path.join(out_dir, f"train_{start_idx}_{end_idx}.bin")
    train_arr = np.array(train_tokens, dtype=np.uint16)
    train_arr.tofile(train_bin_path)
    print(f"Exported {len(train_arr):,} tokens to {train_bin_path} ({train_arr.nbytes / 1e6:.2f} MB)")

    val_bin_path = os.path.join(out_dir, "val.bin")
    if not os.path.exists(val_bin_path):
        print(f"Packing validation set ({len(ts_val):,} stories)...")
        val_texts = [ts_val[i]["text"] for i in range(min(5000, len(ts_val)))]
        val_tokens = pack_text_stream_with_eos(val_texts, tokenizer, add_eos=True)
        val_arr = np.array(val_tokens, dtype=np.uint16)
        val_arr.tofile(val_bin_path)
        print(f"Exported {len(val_arr):,} tokens to {val_bin_path} ({val_arr.nbytes / 1e6:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-tokenize TinyStories into uint16 bin files.")
    parser.add_argument("--tok_dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--out_dir", type=str, default="artifacts/pretrain_cache")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=200000)
    args = parser.parse_args()

    prepare_pretrain_binaries(
        tok_dir=args.tok_dir,
        out_dir=args.out_dir,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
    )
