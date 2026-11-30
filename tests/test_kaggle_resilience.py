"""
Unit tests for Kaggle Resilience Engine.
Verifies Tier 1 interim checkpoints, Tier 2 cloud sync staging, stage namespacing (M0 vs M2), and auto-resume discovery.
"""

import os
import shutil
import sys
import tempfile
import unittest
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.model.transformer import TransformerLM
from src.training.kaggle_resilience import KaggleResilienceEngine


class TestKaggleResilience(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_resilience_")
        self.model = TransformerLM(
            vocab_size=256,
            d_model=64,
            n_layers=2,
            n_heads=2,
            head_dim=32,
            intermediate_size=128,
            max_seq_len=256,
        )
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.engine = KaggleResilienceEngine(
            local_checkpoint_dir=self.test_dir,
            dataset_slug="test-dataset-slug",
            stage="pretrain",
            interim_save_steps=200,
            cloud_sync_steps=1000,
            enabled=False,  # Local mode for test
        )

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_tier1_interim_checkpoint_saving_with_batch_cursor(self):
        """Verifies that Tier 1 interim save atomically saves interim_checkpoint.pt with exact batch cursor."""
        saved_path = self.engine.save_interim_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=None,
            step=200,
            epoch=0,
            val_loss=2.345,
            config={"test": True},
            tokens_processed=50000,
            extra_meta={"next_batch_idx": 42},
        )

        self.assertTrue(os.path.exists(saved_path))
        self.assertEqual(os.path.basename(saved_path), "interim_checkpoint.pt")

        latest_path = os.path.join(self.test_dir, "latest.pt")
        self.assertTrue(os.path.exists(latest_path))

        # Checkpoint contents: verify next_batch_idx is preserved in progress dict
        ckpt = torch.load(saved_path, map_location="cpu")
        self.assertEqual(ckpt["step"], 200)
        self.assertAlmostEqual(ckpt["val_loss"], 2.345)
        self.assertEqual(ckpt["progress"]["next_batch_idx"], 42)
        self.assertIn("model_state_dict", ckpt)
        self.assertIn("optimizer_state_dict", ckpt)

    def test_tier2_pretrain_checkpoint_namespacing(self):
        """Verifies Tier 2 pretrain checkpoint saving namespacing (M0)."""
        step_path = self.engine.save_and_sync_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=None,
            step=1000,
            epoch=1,
            val_loss=1.85,
            config={"test": True},
            is_best=True,
            force_synchronous=True,
            tokens_processed=250000,
            extra_meta={"next_batch_idx": 100},
        )

        self.assertTrue(os.path.exists(step_path))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "weights_pretrain_step_1000.pt")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "best_m0_90m.pt")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "best_m0_90m_weights.pt")))

        # Weights-only checkpoint should NOT have optimizer_state_dict
        weights_ckpt = torch.load(os.path.join(self.test_dir, "best_m0_90m_weights.pt"), map_location="cpu")
        self.assertIn("model_state_dict", weights_ckpt)
        self.assertNotIn("optimizer_state_dict", weights_ckpt)

    def test_tier2_sft_checkpoint_namespacing(self):
        """Verifies Tier 2 SFT checkpoint saving isolates M2 from M0."""
        sft_dir = tempfile.mkdtemp(prefix="test_sft_resilience_")
        try:
            sft_engine = KaggleResilienceEngine(
                local_checkpoint_dir=sft_dir,
                dataset_slug="test-dataset-slug",
                stage="sft_cot",
                enabled=False,
            )
            step_path = sft_engine.save_and_sync_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=None,
                step=500,
                epoch=2,
                val_loss=1.20,
                config={},
                is_best=True,
                force_synchronous=True,
            )
            self.assertTrue(os.path.exists(step_path))
            self.assertTrue(os.path.exists(os.path.join(sft_dir, "best_m2_90m.pt")))
            self.assertTrue(os.path.exists(os.path.join(sft_dir, "best_m2_90m_weights.pt")))
            # Should NOT generate best_m0_90m.pt
            self.assertFalse(os.path.exists(os.path.join(sft_dir, "best_m0_90m.pt")))
        finally:
            shutil.rmtree(sft_dir)

    def test_auto_resume_discovery(self):
        """Verifies auto-resume discovers existing checkpoints and returns None when empty."""
        empty_dir = tempfile.mkdtemp(prefix="empty_dir_")
        try:
            empty_engine = KaggleResilienceEngine(local_checkpoint_dir=empty_dir, enabled=False)
            res = empty_engine.find_auto_resume_checkpoint()
            self.assertIsNone(res)
        finally:
            shutil.rmtree(empty_dir)

        # When interim or latest exists
        self.engine.save_interim_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=None,
            step=400,
            epoch=0,
            val_loss=2.0,
            config={},
        )
        found = self.engine.find_auto_resume_checkpoint()
        self.assertIsNotNone(found)
        self.assertTrue(os.path.exists(found))


if __name__ == "__main__":
    unittest.main()
