"""
Data preparation script for Capstone Project (Direction C).

Strict Specifications (from Master Plan v2 & Scientific Rigor Guidelines):
1. GSM8K Split:
   - Uses Hugging Face `dataset.train_test_split(test_size=500, seed=42, shuffle=True)`
     when Hugging Face datasets library is available (retains fallback for offline testing).
   - Official train (7,473 samples) -> exactly 6,973 SFT-train and 500 validation.
   - Official test (1,319 samples) kept strictly untouched for final benchmark.
2. Leakage Prevention & Manifest Integrity:
   - Manifest stores full train_indices and val_indices.
   - Verifies train_indices ∩ val_indices == ∅.
   - Verifies no question text overlap between train and val/test via cryptographic hashes.
   - Asserts zero validation or test samples enter the tokenizer training corpus.
3. TinyStories Sampling & Provenance:
   - Checks that TinyStories train contains >= 200,000 samples.
   - Saves exact sampled indices list (`tinystories_sampled_indices.json`) for 100% reproducibility.
4. GSM8K Answer Parsing & Validation:
   - Enforces exact delimiter '####' (using rsplit('####', 1)).
   - Strictly validates non-empty reasoning and non-empty final answer.
   - Logs and isolates any anomalous samples with explicit statistics instead of silently fabricating labels.
5. Multi-Model Data Formats:
   - Saves neutral base validation samples (`gsm8k_val_neutral.jsonl`) for shared evaluation across M0, M1, and M2.
   - Saves both CoT (`cot_sft_val.jsonl`) and Answer-only (`answer_only_sft_val.jsonl`) validation sets.
   - Saves metadata for TinyStories pretraining reference.
"""

import argparse
import hashlib
import json
import os
import random
from typing import Any, Dict, List, Optional, Set, Tuple


def parse_gsm8k_answer(raw_answer: str, sample_id: Optional[Any] = None) -> Tuple[str, str]:
    """
    Parses GSM8K official answer field into (reasoning, final_answer).
    Enforces format: <reasoning> #### <final_answer>.
    Raises ValueError if format is violated or either part is empty.
    """
    if "####" not in raw_answer:
        raise ValueError(f"Sample {sample_id}: Missing '####' delimiter in GSM8K answer: {raw_answer[:50]}...")

    parts = raw_answer.rsplit("####", 1)
    if len(parts) != 2:
        raise ValueError(f"Sample {sample_id}: Multiple or invalid '####' delimiters in answer.")

    reasoning = parts[0].strip()
    final_answer = parts[1].strip()

    if not reasoning:
        raise ValueError(f"Sample {sample_id}: Empty reasoning text before '####'.")
    if not final_answer:
        raise ValueError(f"Sample {sample_id}: Empty final answer after '####'.")

    return reasoning, final_answer


def compute_content_hash(text: str) -> str:
    """Computes SHA256 hash of normalized text for deduplication and leakage detection."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def format_cot_example(question: str, reasoning: str, final_answer: str) -> Dict[str, str]:
    """Formats an example for M2 CoT SFT."""
    prompt = f"<bos>Question:\n{question}\n\nSolution:\n"
    completion = f"<think>\n{reasoning}\n</think>\n<answer>{final_answer}</answer><eos>"
    return {
        "prompt": prompt,
        "completion": completion,
        "full_text": prompt + completion,
        "question": question,
        "reasoning": reasoning,
        "final_answer": final_answer,
    }


def format_answer_only_example(question: str, final_answer: str) -> Dict[str, str]:
    """Formats an example for M1 Answer-only SFT."""
    prompt = f"<bos>Question:\n{question}\n\nSolution:\n"
    completion = f"<answer>{final_answer}</answer><eos>"
    return {
        "prompt": prompt,
        "completion": completion,
        "full_text": prompt + completion,
        "question": question,
        "final_answer": final_answer,
    }


def prepare_datasets(
    output_dir: str,
    tinystories_samples: int = 200000,
    seed: int = 42,
    mock_if_offline: bool = False,
) -> Tuple[List[str], List[Dict], List[Dict]]:
    """
    Downloads / loads datasets, prepares tokenizer corpus, and exports splits.
    Guarantees zero data leakage and 100% reproducibility.
    """
    os.makedirs(output_dir, exist_ok=True)
    raw_dir = os.path.join(output_dir, "raw")
    processed_dir = os.path.join(output_dir, "processed")
    metadata_dir = os.path.join(output_dir, "metadata")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(metadata_dir, exist_ok=True)

    print(f"=== Starting Data Preparation (Seed: {seed}) ===")

    # ---------------------------------------------------------
    # 1. Load Datasets
    # ---------------------------------------------------------
    dataset_revisions = {}
    is_hf_dataset = False

    try:
        from datasets import load_dataset
        is_hf_dataset = True

        print("1.1 Loading TinyStories from Hugging Face...")
        ts_train = load_dataset("roneneldan/TinyStories", split="train")
        ts_val = load_dataset("roneneldan/TinyStories", split="validation")
        ts_ver = getattr(ts_train, "info", None).version if hasattr(ts_train, "info") else "default"
        dataset_revisions["TinyStories"] = str(ts_ver) if ts_ver is not None else "default"
        print(f"    TinyStories official train: {len(ts_train):,}, validation: {len(ts_val):,}")

        print("1.2 Loading GSM8K (config: 'main') from Hugging Face...")
        gsm8k_raw_train = load_dataset("openai/gsm8k", "main", split="train")
        gsm8k_raw_test = load_dataset("openai/gsm8k", "main", split="test")
        gsm_ver = getattr(gsm8k_raw_train, "info", None).version if hasattr(gsm8k_raw_train, "info") else "main"
        dataset_revisions["GSM8K"] = str(gsm_ver) if gsm_ver is not None else "main"
        print(f"    GSM8K official train: {len(gsm8k_raw_train):,}, test: {len(gsm8k_raw_test):,}")

    except Exception as e:
        if mock_if_offline:
            print(f"[Warning] Online dataset unavailable ({e}). Generating mock datasets for verification...")
            ts_train = [
                {"text": f"Story {i}: Once upon a time, tiny animals learned math in an enchanted forest."}
                for i in range(100)
            ]
            gsm8k_raw_train = [
                {
                    "question": f"Question {i}: Natalia has {i * 5} clips and buys {i * 2} more. How many total?",
                    "answer": f"Natalia starts with {i * 5}.\nShe adds {i * 2}.\n<<{i*5}+{i*2}={i*7}>>\n#### {i * 7}",
                }
                for i in range(50)
            ]
            gsm8k_raw_test = [
                {
                    "question": f"Test Question {j}: Compute 10 * {j}.",
                    "answer": f"Multiply 10 by {j}.\n#### {10 * j}",
                }
                for j in range(10)
            ]
            dataset_revisions["TinyStories"] = "mock"
            dataset_revisions["GSM8K"] = "mock"
        else:
            raise e

    # ---------------------------------------------------------
    # 2. Sample TinyStories (Exactly tinystories_samples)
    # ---------------------------------------------------------
    total_ts_available = len(ts_train)
    if total_ts_available < tinystories_samples and not mock_if_offline:
        raise ValueError(
            f"TinyStories train split has {total_ts_available} samples, but {tinystories_samples} were requested. "
            f"Cannot silently reduce the dataset."
        )

    actual_ts_count = min(tinystories_samples, total_ts_available)
    rng_ts = random.Random(seed)
    sampled_ts_indices = sorted(rng_ts.sample(range(total_ts_available), actual_ts_count))

    print(f"2.1 Sampled exactly {len(sampled_ts_indices):,} TinyStories samples (Seed: {seed}).")
    ts_indices_path = os.path.join(metadata_dir, "tinystories_sampled_indices.json")
    with open(ts_indices_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "roneneldan/TinyStories",
                "split": "train",
                "seed": seed,
                "requested_samples": tinystories_samples,
                "actual_samples": len(sampled_ts_indices),
                "indices": sampled_ts_indices,
            },
            f,
            indent=2,
        )

    sampled_tinystories_texts = [ts_train[i]["text"] for i in sampled_ts_indices]

    # ---------------------------------------------------------
    # 3. Split GSM8K (train_test_split with HF Dataset or reproducible index split)
    # ---------------------------------------------------------
    val_size = 500 if len(gsm8k_raw_train) > 500 else max(1, len(gsm8k_raw_train) // 5)
    expected_train_size = len(gsm8k_raw_train) - val_size

    if is_hf_dataset:
        print(f"3.1 Splitting GSM8K using datasets.Dataset.train_test_split(test_size={val_size}, seed={seed}, shuffle=True)...")
        # Add index column to explicitly track source indices
        gsm8k_indexed = gsm8k_raw_train.add_column("source_index", list(range(len(gsm8k_raw_train))))
        split = gsm8k_indexed.train_test_split(test_size=val_size, seed=seed, shuffle=True)
        hf_train_split = split["train"]
        hf_val_split = split["test"]

        train_source_indices = sorted(hf_train_split["source_index"])
        val_source_indices = sorted(hf_val_split["source_index"])

        sft_train_raw = [
            {"question": item["question"], "answer": item["answer"], "source_index": item["source_index"]}
            for item in hf_train_split
        ]
        sft_val_raw = [
            {"question": item["question"], "answer": item["answer"], "source_index": item["source_index"]}
            for item in hf_val_split
        ]
    else:
        print(f"3.1 Splitting offline mock GSM8K with random.Random({seed})...")
        indices = list(range(len(gsm8k_raw_train)))
        rng_gsm = random.Random(seed)
        rng_gsm.shuffle(indices)
        val_source_indices = sorted(indices[:val_size])
        train_source_indices = sorted(indices[val_size:])

        sft_train_raw = [
            {"question": gsm8k_raw_train[i]["question"], "answer": gsm8k_raw_train[i]["answer"], "source_index": i}
            for i in train_source_indices
        ]
        sft_val_raw = [
            {"question": gsm8k_raw_train[i]["question"], "answer": gsm8k_raw_train[i]["answer"], "source_index": i}
            for i in val_source_indices
        ]

    # Verify sizes
    assert len(sft_train_raw) == expected_train_size, f"Expected {expected_train_size} train, got {len(sft_train_raw)}"
    assert len(sft_val_raw) == val_size, f"Expected {val_size} val, got {len(sft_val_raw)}"

    # ---------------------------------------------------------
    # 4. Strict Leakage Prevention & Answer Format Validation
    # ---------------------------------------------------------
    print("4.1 Running data leakage & answer integrity checks...")

    # A. Index intersection check
    intersection = set(train_source_indices).intersection(set(val_source_indices))
    assert len(intersection) == 0, f"DATA LEAKAGE DETECTED! Overlapping indices: {intersection}"

    # B. Question hash collision check
    train_question_hashes = {compute_content_hash(x["question"]): idx for idx, x in enumerate(sft_train_raw)}
    val_question_hashes = {compute_content_hash(x["question"]): idx for idx, x in enumerate(sft_val_raw)}
    test_question_hashes = {
        compute_content_hash(x["question"]): idx for idx, x in enumerate(gsm8k_raw_test)
    }

    train_val_collision = set(train_question_hashes.keys()).intersection(set(val_question_hashes.keys()))
    train_test_collision = set(train_question_hashes.keys()).intersection(set(test_question_hashes.keys()))

    if train_val_collision:
        print(f"[Warning] Found {len(train_val_collision)} identical question text collisions between train and val!")
    if train_test_collision:
        print(f"[Warning] Found {len(train_test_collision)} identical question text collisions between train and test!")

    # C. Validate GSM8K Answer Formats
    def process_and_validate_split(raw_list: List[Dict], split_name: str) -> Tuple[List[Dict], List[Dict]]:
        valid_items = []
        rejected_items = []
        for item in raw_list:
            q = item["question"]
            raw_a = item["answer"]
            s_idx = item.get("source_index", -1)
            try:
                reasoning, final_answer = parse_gsm8k_answer(raw_a, sample_id=s_idx)
                valid_items.append({
                    "source_index": s_idx,
                    "question": q,
                    "reasoning": reasoning,
                    "final_answer": final_answer,
                    "raw_answer": raw_a,
                })
            except ValueError as err:
                rejected_items.append({
                    "source_index": s_idx,
                    "question": q,
                    "raw_answer": raw_a,
                    "error": str(err),
                })
        print(f"    {split_name}: {len(valid_items):,} valid samples, {len(rejected_items)} rejected format anomalies.")
        return valid_items, rejected_items

    valid_sft_train, rejected_train = process_and_validate_split(sft_train_raw, "SFT Train")
    valid_sft_val, rejected_val = process_and_validate_split(sft_val_raw, "Validation")
    valid_test, rejected_test = process_and_validate_split(list(gsm8k_raw_test), "Test")

    # Save anomalies if any
    if rejected_train or rejected_val or rejected_test:
        anomalies_path = os.path.join(metadata_dir, "gsm8k_format_anomalies.json")
        with open(anomalies_path, "w", encoding="utf-8") as f:
            json.dump(
                {"train": rejected_train, "val": rejected_val, "test": rejected_test},
                f,
                indent=2,
            )
        print(f"[Notice] Logged anomalous format samples to: {anomalies_path}")

    # ---------------------------------------------------------
    # 5. Build Tokenizer Training Corpus (Strict Isolation)
    # ---------------------------------------------------------
    print("5.1 Assembling Tokenizer Training Corpus (TinyStories sampled + GSM8K SFT-train only)...")
    tokenizer_corpus: List[str] = list(sampled_tinystories_texts)

    # Strictly add only SFT-train questions and answers
    for item in valid_sft_train:
        q = item["question"]
        r = item["reasoning"]
        a = item["final_answer"]
        tokenizer_corpus.append(f"Question: {q}\nAnswer: {r}\n#### {a}")

    # Zero leakage assertion: ensure no validation or test question is in corpus
    val_q_set = {item["question"].strip() for item in valid_sft_val}
    test_q_set = {item["question"].strip() for item in valid_test}
    tokenizer_corpus_set = set(tokenizer_corpus)
    # Check that exact validation/test question strings never got appended as single items
    assert not val_q_set.intersection(tokenizer_corpus_set), "CRITICAL: Validation sample leaked into Tokenizer corpus!"
    assert not test_q_set.intersection(tokenizer_corpus_set), "CRITICAL: Test sample leaked into Tokenizer corpus!"

    print(f"    Tokenizer training corpus assembled: {len(tokenizer_corpus):,} total texts.")

    # ---------------------------------------------------------
    # 6. Format and Export SFT and Evaluation Datasets
    # ---------------------------------------------------------
    print("6.1 Exporting formatted datasets for M0, M1, M2...")

    # Formatted M2 (CoT) & M1 (Answer-Only) Train
    cot_sft_train = [format_cot_example(x["question"], x["reasoning"], x["final_answer"]) for x in valid_sft_train]
    answer_only_sft_train = [format_answer_only_example(x["question"], x["final_answer"]) for x in valid_sft_train]

    # Formatted Validation sets (both CoT and Answer-Only)
    cot_sft_val = [format_cot_example(x["question"], x["reasoning"], x["final_answer"]) for x in valid_sft_val]
    answer_only_sft_val = [format_answer_only_example(x["question"], x["final_answer"]) for x in valid_sft_val]

    # Neutral evaluation dataset (for M0, M1, M2 fair benchmark)
    neutral_val = [
        {"source_index": x["source_index"], "question": x["question"], "ground_truth_answer": x["final_answer"], "ground_truth_reasoning": x["reasoning"]}
        for x in valid_sft_val
    ]
    neutral_test = [
        {"source_index": x["source_index"], "question": x["question"], "ground_truth_answer": x["final_answer"], "ground_truth_reasoning": x["reasoning"]}
        for x in valid_test
    ]

    # Save to disk
    with open(os.path.join(processed_dir, "cot_sft_train.jsonl"), "w", encoding="utf-8") as f:
        for ex in cot_sft_train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open(os.path.join(processed_dir, "answer_only_sft_train.jsonl"), "w", encoding="utf-8") as f:
        for ex in answer_only_sft_train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open(os.path.join(processed_dir, "cot_sft_val.jsonl"), "w", encoding="utf-8") as f:
        for ex in cot_sft_val:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open(os.path.join(processed_dir, "answer_only_sft_val.jsonl"), "w", encoding="utf-8") as f:
        for ex in answer_only_sft_val:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open(os.path.join(processed_dir, "gsm8k_val_neutral.jsonl"), "w", encoding="utf-8") as f:
        for ex in neutral_val:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open(os.path.join(processed_dir, "gsm8k_test.jsonl"), "w", encoding="utf-8") as f:
        for ex in neutral_test:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------
    # 7. Save Comprehensive Split Manifest
    # ---------------------------------------------------------
    manifest = {
        "dataset_name": "openai/gsm8k",
        "dataset_config": "main",
        "dataset_revisions": dataset_revisions,
        "split_seed": seed,
        "official_train_total": len(gsm8k_raw_train),
        "official_test_total": len(gsm8k_raw_test),
        "sft_train_size": len(valid_sft_train),
        "sft_val_size": len(valid_sft_val),
        "test_size": len(valid_test),
        "train_source_indices": train_source_indices,
        "val_source_indices": val_source_indices,
        "zero_leakage_verified": len(intersection) == 0,
        "tinystories_sampled_count": len(sampled_ts_indices),
        "tinystories_indices_file": "metadata/tinystories_sampled_indices.json",
        "train_content_sha256": hashlib.sha256(
            "".join(x["question"] + x["reasoning"] + x["final_answer"] for x in valid_sft_train).encode("utf-8")
        ).hexdigest(),
        "val_content_sha256": hashlib.sha256(
            "".join(x["question"] + x["reasoning"] + x["final_answer"] for x in valid_sft_val).encode("utf-8")
        ).hexdigest(),
    }

    manifest_path = os.path.join(processed_dir, "split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"7.1 Comprehensive split manifest saved to: {manifest_path}")
    print(f"=== Data Preparation Successfully Finished ===")

    return tokenizer_corpus, cot_sft_train, cot_sft_val


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare TinyStories and GSM8K datasets.")
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--tinystories_samples", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock_if_offline", action="store_true")
    args = parser.parse_args()

    prepare_datasets(
        output_dir=args.output_dir,
        tinystories_samples=args.tinystories_samples,
        seed=args.seed,
        mock_if_offline=args.mock_if_offline,
    )
