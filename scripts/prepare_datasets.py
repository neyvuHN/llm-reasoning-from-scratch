"""
Executable CLI script for preparing and tokenizing datasets.
Can run locally or in a Kaggle notebook.
"""

import argparse
import os
import sys

# Ensure src can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.prepare_data import prepare_datasets
from src.tokenizer.bpe import ByteLevelBPETokenizer


def main():
    parser = argparse.ArgumentParser(description="Prepare datasets and optionally train tokenizer.")
    parser.add_argument("--output_dir", type=str, default="data", help="Output directory for data")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts/tokenizer", help="Output directory for tokenizer")
    parser.add_argument("--tinystories_samples", type=int, default=200000)
    parser.add_argument("--vocab_size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_tokenizer", action="store_true", help="Train BPE tokenizer on assembled corpus")
    parser.add_argument("--mock_if_offline", action="store_true", help="Generate mock data if offline")
    args = parser.parse_args()

    tokenizer_corpus, cot_train, cot_val = prepare_datasets(
        output_dir=args.output_dir,
        tinystories_samples=args.tinystories_samples,
        seed=args.seed,
        mock_if_offline=args.mock_if_offline,
    )

    if args.train_tokenizer:
        print(f"\n--- Training BPE Tokenizer (Target vocab size: {args.vocab_size}) ---")
        tokenizer = ByteLevelBPETokenizer(vocab_size=args.vocab_size)
        tokenizer.train(tokenizer_corpus, vocab_size=args.vocab_size, min_frequency=2, verbose=True)
        tokenizer.save(args.artifacts_dir)
        print(f"Tokenizer saved to {args.artifacts_dir}")


if __name__ == "__main__":
    main()
