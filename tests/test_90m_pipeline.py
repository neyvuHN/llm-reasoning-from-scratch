"""
Unit tests for 90M Pipeline: Joint Data Preparation & Memmap Loading.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from scripts.prepare_90m_joint_pretrain import prepare_90m_joint_dataset
from src.data.dataset import BinaryPretrainDataset


class Test90MPipeline(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_pipeline_")
        self.tok_dir = os.path.join(
            os.path.dirname(__file__), "..", "artifacts", "tokenizer"
        )

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_joint_data_preparation_and_memmap_dataset(self):
        """Verifies end-to-end mock joint data preparation and BinaryPretrainDataset loading."""
        manifest = prepare_90m_joint_dataset(
            tok_dir=self.tok_dir,
            out_dir=self.test_dir,
            gsm8k_test_path="non_existent.jsonl",
            num_stories_samples=40,
            num_math_samples=20,
            val_ratio=0.1,
            seed=42,
            mock_if_offline=True,
            chunk_size=20,
        )

        train_bin = manifest["train_bin_path"]
        val_bin = manifest["val_bin_path"]

        self.assertTrue(os.path.exists(train_bin))
        self.assertTrue(os.path.exists(val_bin))
        self.assertGreater(manifest["train_tokens_total"], 0)
        self.assertGreater(manifest["val_tokens_total"], 0)

        # Verify BinaryPretrainDataset can load and batch from the uint16 file
        seq_len = 64
        dataset = BinaryPretrainDataset(train_bin, seq_len=seq_len)
        self.assertGreater(len(dataset), 0)

        item = dataset[0]
        self.assertIn("input_ids", item)
        self.assertIn("labels", item)
        self.assertEqual(item["input_ids"].shape[0], seq_len)
        self.assertEqual(item["labels"].shape[0], seq_len)
        # BinaryPretrainDataset clones input_ids into labels for downstream Contract A shifting
        self.assertTrue((item["input_ids"] == item["labels"]).all())

    def test_offline_strict_guard_without_mock_flag(self):
        """Verifies that missing benchmark or datasets raises RuntimeError when mock_if_offline=False (P0.3)."""
        with self.assertRaises(RuntimeError):
            prepare_90m_joint_dataset(
                tok_dir=self.tok_dir,
                out_dir=self.test_dir,
                gsm8k_test_path="non_existent_reference.jsonl",
                num_stories_samples=10,
                num_math_samples=10,
                mock_if_offline=False,
            )


if __name__ == "__main__":
    unittest.main()
