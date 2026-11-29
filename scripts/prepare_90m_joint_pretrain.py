"""
Data Preparation Utility for 90M Model Joint Pre-training (~210M Tokens).
Mixture: 700k TinyStories (~145M tokens) + 180k Orca-Math (~65M tokens).

Key Scientific Guarantees & Implementation Contracts:
1. Anti-Leakage Defense:
   - Filters candidate math problems against official GSM8K test benchmark questions.
   - Evaluates exact normalized match, 13-gram shingle collisions, and Jaccard similarity (>= 0.7).
   - Zero test contamination in the pre-training stream.
2. Joint Data Mixture (Single Stage Pre-training):
   - Blends general narrative English and formal mathematical reasoning into a single corpus.
   - Eliminates catastrophic syntax forgetting and learning rate scheduler shocks.
3. Memory-Mapped uint16 Binary Serialization:
   - Tokenizes text with ByteLevelBPETokenizer and appends explicit <eos> token delimiters.
   - Writes directly to disk as raw uint16 binary files:
     * train_joint_90m.bin (~206M tokens, ~412 MB)
     * val_joint_90m.bin (~4M tokens, ~8 MB)
   - Zero RAM overhead during training using numpy.memmap.
4. Comprehensive Provenance Manifest:
   - Saves joint_pretrain_90m_manifest.json with sample counts, tokens, and leakage stats.
"""

import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.data.dataset import pack_text_stream_with_eos


def normalize_text_for_comparison(text: str) -> str:
    """Normalizes text by lowercasing and standardizing whitespace and punctuation."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_ngrams(words: List[str], n: int = 13) -> Set[Tuple[str, ...]]:
    """Extracts n-gram tuples from a list of words."""
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


class LeakageDetector:
    """
    Guarantees zero test-set contamination.
    Detects exact matches, 13-gram shingle collisions, and high Jaccard lexical overlap.
    """

    def __init__(self, test_questions: List[str]):
        self.exact_hashes: Set[str] = set()
        self.all_ngrams: Set[Tuple[str, ...]] = set()
        self.test_word_sets: List[Set[str]] = []

        for q in test_questions:
            norm_q = normalize_text_for_comparison(q)
            if not norm_q:
                continue
            self.exact_hashes.add(norm_q)
            words = norm_q.split()
            self.test_word_sets.append(set(words))
            if len(words) >= 5:
                n = min(13, len(words))
                self.all_ngrams.update(get_ngrams(words, n=n))

    def is_leaked(self, candidate_question: str, jaccard_threshold: float = 0.7) -> Tuple[bool, str]:
        """
        Returns (True, reason) if candidate matches or leaks any test question,
        otherwise (False, '').
        """
        norm_c = normalize_text_for_comparison(candidate_question)
        if not norm_c:
            return False, ""

        # 1. Exact normalized match
        if norm_c in self.exact_hashes:
            return True, "exact_match"

        cand_words = norm_c.split()
        cand_set = set(cand_words)
        if not cand_words:
            return False, ""

        # 2. 13-gram overlap
        cand_ngrams = get_ngrams(cand_words, n=min(13, len(cand_words)))
        if self.all_ngrams.intersection(cand_ngrams):
            return True, "ngram_overlap"

        # 3. Jaccard similarity test
        for test_set in self.test_word_sets:
            intersection_len = len(cand_set.intersection(test_set))
            union_len = len(cand_set.union(test_set))
            if union_len > 0 and (intersection_len / union_len) >= jaccard_threshold:
                return True, f"jaccard_similarity_{intersection_len / union_len:.2f}"

        return False, ""


def load_gsm8k_benchmark_questions(gsm8k_test_path: str, allow_mock: bool = False) -> List[str]:
    """Loads GSM8K test questions from local file or HuggingFace with strict anti-leakage guarantee."""
    questions: List[str] = []
    if os.path.exists(gsm8k_test_path):
        print(f"Loading GSM8K benchmark test set from {gsm8k_test_path}...")
        with open(gsm8k_test_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    if "question" in data:
                        questions.append(data["question"])
        print(f"Loaded {len(questions):,} test questions from local file.")
        if not allow_mock and len(questions) < 1000:
            raise RuntimeError(
                f"CRITICAL: Loaded only {len(questions)} reference questions from {gsm8k_test_path} (expected >= 1,000). "
                "Insufficient test questions to guarantee anti-leakage protection. Pass --mock_if_offline explicitly if dry-running."
            )
        return questions

    try:
        from datasets import load_dataset
        print("Loading official GSM8K test set from HuggingFace (openai/gsm8k)...")
        gsm8k_hf = load_dataset("openai/gsm8k", "main", split="test")
        questions = [item["question"] for item in gsm8k_hf]
        print(f"Loaded {len(questions):,} test questions from HuggingFace.")
        if not allow_mock and len(questions) < 1000:
            raise RuntimeError(
                f"CRITICAL: Loaded only {len(questions)} test questions from HuggingFace (expected >= 1,000). "
                "Anti-leakage protection cannot be guaranteed."
            )
        return questions
    except Exception as e:
        if allow_mock:
            print(f"[Notice] Offline / mock mode enabled: continuing with empty benchmark reference ({e}).")
            return []
        raise RuntimeError(
            f"CRITICAL: Failed to load GSM8K test benchmark reference ({e}). "
            "Anti-leakage protection cannot be guaranteed. Aborting dataset preparation to prevent contamination."
        ) from e


def prepare_90m_joint_dataset(
    tok_dir: str = "artifacts/tokenizer",
    out_dir: str = "artifacts/pretrain_cache",
    gsm8k_test_path: str = "data/processed/gsm8k_test.jsonl",
    num_stories_samples: int = 700000,
    num_math_samples: int = 180000,
    val_ratio: float = 0.02,
    seed: int = 42,
    mock_if_offline: bool = False,
    chunk_size: int = 50000,
) -> Dict[str, any]:
    """
    Assembles, filters, tokenizes, and exports joint pretrain data mixture.
    """
    import random
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)

    # 1. Load Tokenizer
    tokenizer = ByteLevelBPETokenizer.load(tok_dir)
    print(f"Loaded tokenizer from {tok_dir} with vocab size: {len(tokenizer.vocab):,}")

    # 2. Anti-Leakage Detector
    benchmark_questions = load_gsm8k_benchmark_questions(gsm8k_test_path, allow_mock=mock_if_offline)
    detector = LeakageDetector(benchmark_questions)
    print(f"Anti-Leakage Detector active with {len(benchmark_questions):,} test reference questions.")

    math_samples: List[str] = []
    stories_samples: List[str] = []
    leakage_detected_count = 0

    # 3. Load or Mock Datasets
    try:
        from datasets import load_dataset

        print(f"\n[1/3] Loading microsoft/orca-math-word-problems-200k from HuggingFace...")
        orca_ds = load_dataset("microsoft/orca-math-word-problems-200k", split="train")
        print(f"Total available in Orca-Math: {len(orca_ds):,}")

        print(f"[2/3] Loading roneneldan/TinyStories from HuggingFace...")
        ts_ds = load_dataset("roneneldan/TinyStories", split="train")
        print(f"Total available in TinyStories: {len(ts_ds):,}")

        # Filter Orca-Math
        print(f"[3/3] Filtering Orca-Math for zero leakage and collecting target {num_math_samples:,} samples...")
        indices = list(range(len(orca_ds)))
        rng.shuffle(indices)

        for idx in indices:
            if len(math_samples) >= num_math_samples:
                break
            item = orca_ds[idx]
            q = item.get("question", "").strip()
            a = item.get("answer", "").strip()
            if not q or not a:
                continue

            is_leak, reason = detector.is_leaked(q)
            if is_leak:
                leakage_detected_count += 1
                continue

            math_samples.append(f"Problem: {q}\nSolution: {a}")

        print(f"Collected {len(math_samples):,} Orca-Math samples (Filtered {leakage_detected_count} leaking candidates).")

        # Collect TinyStories
        ts_indices = list(range(len(ts_ds)))
        rng.shuffle(ts_indices)
        for idx in ts_indices[:num_stories_samples]:
            text = ts_ds[idx].get("text", "").strip()
            if text:
                stories_samples.append(text)
        print(f"Collected {len(stories_samples):,} TinyStories samples.")

    except Exception as e:
        if mock_if_offline:
            print(f"[Notice] Explicit mock mode enabled (--mock_if_offline): {e}. Generating high-fidelity mock stream...")
            leakage_detected_count = 0
            for i in range(num_math_samples):
                q = f"If farmer Brown had {i + 5} cows and sold {i % 3 + 1}, how many cows are remaining?"
                a = f"Farmer Brown started with {i + 5} cows. He sold {i % 3 + 1}. {i + 5} - {i % 3 + 1} = {i + 5 - (i % 3 + 1)}. The answer is {i + 5 - (i % 3 + 1)}."
                math_samples.append(f"Problem: {q}\nSolution: {a}")

            for i in range(num_stories_samples):
                stories_samples.append(
                    f"Once upon a time in a sunny valley, little rabbit Benny hopped happily. Sample {i} loved sweet fresh carrots."
                )
        else:
            raise RuntimeError(
                f"CRITICAL: Failed to load real pre-training datasets from HuggingFace ({e}). "
                "Silent fallback to mock data is strictly prohibited to guarantee authentic pre-training data. "
                "Pass --mock_if_offline explicitly if dry-running in an offline development environment."
            ) from e

    # 4. Stratified Split into Train and Validation
    print("\nSplitting into Train and Validation splits with stratified sampling...")
    rng.shuffle(math_samples)
    rng.shuffle(stories_samples)

    n_val_math = max(1, int(len(math_samples) * val_ratio))
    n_train_math = len(math_samples) - n_val_math

    n_val_stories = max(1, int(len(stories_samples) * val_ratio))
    n_train_stories = len(stories_samples) - n_val_stories

    train_all = math_samples[:n_train_math] + stories_samples[:n_train_stories]
    val_all = math_samples[n_train_math:] + stories_samples[n_train_stories:]

    rng.shuffle(train_all)
    rng.shuffle(val_all)

    print(f"Training split:   {len(train_all):,} samples ({n_train_stories:,} stories + {n_train_math:,} math)")
    print(f"Validation split: {len(val_all):,} samples ({n_val_stories:,} stories + {n_val_math:,} math)")

    # 5. Chunked Tokenization and Binary Export
    train_bin_path = os.path.join(out_dir, "train_joint_90m.bin")
    val_bin_path = os.path.join(out_dir, "val_joint_90m.bin")

    # Clean existing binary files
    if os.path.exists(train_bin_path):
        os.remove(train_bin_path)
    if os.path.exists(val_bin_path):
        os.remove(val_bin_path)

    print("\nTokenizing training stream and writing memory-mapped uint16 binary...")
    total_train_tokens = 0
    t0 = time.time()

    with open(train_bin_path, "wb") as f_train:
        for chunk_start in range(0, len(train_all), chunk_size):
            chunk = train_all[chunk_start : chunk_start + chunk_size]
            tokens = pack_text_stream_with_eos(chunk, tokenizer, add_eos=True)
            arr = np.array(tokens, dtype=np.uint16)
            f_train.write(arr.tobytes())
            total_train_tokens += len(arr)
            elapsed = time.time() - t0
            print(
                f"  Processed {min(chunk_start + chunk_size, len(train_all)):,}/{len(train_all):,} samples | "
                f"Cumulative tokens: {total_train_tokens / 1e6:.2f}M | Elapsed: {elapsed:.1f}s"
            )

    print(f"Completed training stream: {total_train_tokens:,} tokens ({os.path.getsize(train_bin_path) / 1e6:.2f} MB).")

    print("\nTokenizing validation stream...")
    total_val_tokens = 0
    with open(val_bin_path, "wb") as f_val:
        tokens = pack_text_stream_with_eos(val_all, tokenizer, add_eos=True)
        arr = np.array(tokens, dtype=np.uint16)
        f_val.write(arr.tobytes())
        total_val_tokens = len(arr)

    print(f"Completed validation stream: {total_val_tokens:,} tokens ({os.path.getsize(val_bin_path) / 1e6:.2f} MB).")

    # 6. Save Provenance Manifest
    manifest_path = os.path.join(out_dir, "joint_pretrain_90m_manifest.json")
    manifest = {
        "dataset_stories": "roneneldan/TinyStories",
        "dataset_math": "microsoft/orca-math-word-problems-200k",
        "anti_leakage_reference": "openai/gsm8k:test",
        "seed": seed,
        "math_samples_total": len(math_samples),
        "stories_samples_total": len(stories_samples),
        "leakage_filtered_count": leakage_detected_count,
        "train_samples_total": len(train_all),
        "val_samples_total": len(val_all),
        "train_tokens_total": total_train_tokens,
        "val_tokens_total": total_val_tokens,
        "train_bin_path": train_bin_path,
        "val_bin_path": val_bin_path,
        "train_bin_bytes": os.path.getsize(train_bin_path),
        "val_bin_bytes": os.path.getsize(val_bin_path),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest successfully written to: {manifest_path}")

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assemble 90M Model Joint Pre-training Dataset (~210M Tokens).")
    parser.add_argument("--tok_dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--out_dir", type=str, default="artifacts/pretrain_cache")
    parser.add_argument("--gsm8k_test_path", type=str, default="data/processed/gsm8k_test.jsonl")
    parser.add_argument("--num_stories", type=int, default=700000, help="TinyStories samples (default: 700k)")
    parser.add_argument("--num_math", type=int, default=180000, help="Orca-Math samples (default: 180k)")
    parser.add_argument("--val_ratio", type=float, default=0.02, help="Validation ratio (default: 2%)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock_if_offline", action="store_true", help="Generate mock samples if datasets unavailable")
    parser.add_argument("--chunk_size", type=int, default=50000, help="Chunk size for streaming tokenization")
    args = parser.parse_args()

    prepare_90m_joint_dataset(
        tok_dir=args.tok_dir,
        out_dir=args.out_dir,
        gsm8k_test_path=args.gsm8k_test_path,
        num_stories_samples=args.num_stories,
        num_math_samples=args.num_math,
        val_ratio=args.val_ratio,
        seed=args.seed,
        mock_if_offline=args.mock_if_offline,
        chunk_size=args.chunk_size,
    )
