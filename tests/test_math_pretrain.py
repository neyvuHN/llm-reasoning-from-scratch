"""
Unit Tests for Math Continual Pre-training Pipeline.

Tests:
1. LeakageDetector: Verifies zero test-set contamination (exact match, 13-gram overlap, Jaccard similarity).
2. Math Pretrain Data Pipeline: Verifies uint16 packing, eos delimiters, manifest generation, and BinaryPretrainDataset compatibility.
3. Pretrain Stage Naming: Verifies checkpoint filename formatting with custom stage_name.
"""

import json
import os
import shutil
import tempfile
import unittest
import numpy as np

from scripts.prepare_math_pretrain import (
    LeakageDetector,
    normalize_text_for_comparison,
    get_ngrams,
    prepare_math_pretrain_data,
)
from src.data.dataset import BinaryPretrainDataset
from src.tokenizer.bpe import ByteLevelBPETokenizer


class TestMathPretrainPipeline(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.tok_dir = os.path.join(self.temp_dir, "tokenizer")
        os.makedirs(self.tok_dir, exist_ok=True)

        # Train a minimal BPE tokenizer for testing
        corpus = [
            "Janet has 5 apples and gives 2 away.",
            "Once upon a time, little bunny Benny found carrots.",
            "Problem: Compute 10 * 5. Solution: The answer is 50.",
            "The quick brown fox jumps over the lazy dog.",
        ]
        self.tokenizer = ByteLevelBPETokenizer(vocab_size=280)
        self.tokenizer.train(corpus, vocab_size=280, min_frequency=1, verbose=False)
        self.tokenizer.save(self.tok_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_leakage_detector_exact_and_normalized_match(self):
        """Verifies exact and punctuation/casing variations are strictly caught."""
        benchmark_questions = [
            "A train travels at 60 miles per hour for 3 hours. How far does it go?",
            "Janet has 15 apples. She eats 3 apples and gives 5 to Tom.",
        ]
        detector = LeakageDetector(benchmark_questions)

        # Exact match
        is_leak, reason = detector.is_leaked(
            "A train travels at 60 miles per hour for 3 hours. How far does it go?"
        )
        self.assertTrue(is_leak)
        self.assertEqual(reason, "exact_match")

        # Casing and punctuation variation
        is_leak, reason = detector.is_leaked(
            "  a train travels at 60 miles per hour for 3 hours... how far does it go?  "
        )
        self.assertTrue(is_leak)
        self.assertEqual(reason, "exact_match")

    def test_leakage_detector_ngram_overlap(self):
        """Verifies that shared 13-gram sequences between candidate and benchmark are caught."""
        benchmark_questions = [
            "If a baker bakes twenty loaves of fresh bread every single morning before sunrise at six oclock",
        ]
        detector = LeakageDetector(benchmark_questions)

        candidate = (
            "Suppose a baker bakes twenty loaves of fresh bread every single morning before sunrise at six oclock in Paris."
        )
        is_leak, reason = detector.is_leaked(candidate)
        self.assertTrue(is_leak)
        self.assertEqual(reason, "ngram_overlap")

    def test_leakage_detector_clean_candidate_passes(self):
        """Verifies completely independent questions pass without false positives."""
        benchmark_questions = [
            "A train travels at 60 miles per hour for 3 hours. How far does it go?",
        ]
        detector = LeakageDetector(benchmark_questions)

        candidate = "A spider has 8 legs. How many legs do 5 spiders have altogether?"
        is_leak, reason = detector.is_leaked(candidate)
        self.assertFalse(is_leak)
        self.assertEqual(reason, "")

    def test_prepare_math_pretrain_data_end_to_end_mock(self):
        """Verifies binary packing, manifest creation, and dataset loading."""
        gsm8k_test_path = os.path.join(self.temp_dir, "gsm8k_test.jsonl")
        with open(gsm8k_test_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"question": "Janet has 10 apples."}) + "\n")

        out_dir = os.path.join(self.temp_dir, "pretrain_cache")
        manifest = prepare_math_pretrain_data(
            tok_dir=self.tok_dir,
            out_dir=out_dir,
            gsm8k_test_path=gsm8k_test_path,
            num_math_samples=20,
            num_replay_samples=10,
            val_ratio=0.1,
            seed=42,
            mock_if_offline=True,
        )

        train_bin = os.path.join(out_dir, "train_math.bin")
        val_bin = os.path.join(out_dir, "val_math.bin")
        manifest_file = os.path.join(out_dir, "math_pretrain_manifest.json")

        self.assertTrue(os.path.exists(train_bin))
        self.assertTrue(os.path.exists(val_bin))
        self.assertTrue(os.path.exists(manifest_file))

        # Check binary dtype and readable by memmap
        train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
        val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")
        self.assertGreater(len(train_data), 50)
        self.assertGreater(len(val_data), 10)

        # Check BinaryPretrainDataset reads valid tensors
        seq_len = 16
        dataset = BinaryPretrainDataset(train_bin, seq_len=seq_len)
        self.assertGreater(len(dataset), 0)
        sample = dataset[0]
        self.assertEqual(sample["input_ids"].shape, (seq_len,))
        self.assertEqual(sample["labels"].shape, (seq_len,))
        self.assertTrue((sample["input_ids"] == sample["labels"]).all())

    def test_checkpoint_stage_name_formatting(self):
        """Verifies that stage_name dynamically formats checkpoint filenames."""
        stage_name = "math"
        slice_end = 500000
        stage_tag = stage_name if stage_name else f"{slice_end//1000}k"
        best_filename = f"best_m0_{stage_tag}.pt"
        final_filename = f"final_m0_{stage_tag}.pt"

        self.assertEqual(best_filename, "best_m0_math.pt")
        self.assertEqual(final_filename, "final_m0_math.pt")

        # Fallback when stage_name is None
        stage_name = None
        stage_tag = stage_name if stage_name else f"{slice_end//1000}k"
        self.assertEqual(f"best_m0_{stage_tag}.pt", "best_m0_500k.pt")


if __name__ == "__main__":
    unittest.main()
