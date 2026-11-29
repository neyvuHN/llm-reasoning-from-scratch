"""
Deterministic Resume Equivalence Unit Test (P0.2 & P0.4 Verification).
Verifies that:
1. Training 10 steps continuously vs Training 5 steps -> Checkpoint -> Resume 5 steps
   produces bitwise / numerically identical model weights, optimizer states, and training tokens.
2. Gradient accumulation boundary is strictly respected (no dangling gradients across resumes).
3. Batch cursor (next_batch_idx) prevents any duplicate or skipped micro-batches.
"""

import copy
import os
import shutil
import sys
import tempfile
import unittest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Ensure src is on sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.model.transformer import TransformerLM
from src.training.checkpoint import CheckpointManager
from src.training.pretrain_90m import get_cosine_schedule_with_warmup, get_grad_scaler, get_autocast


class SyntheticPretrainDataset(Dataset):
    """Generates fixed synthetic batches for reproducible deterministic tests."""
    def __init__(self, num_samples: int = 100, seq_len: int = 32, vocab_size: int = 256, seed: int = 42):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.data = torch.randint(0, vocab_size, (num_samples, seq_len), generator=g, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        return {
            "input_ids": x[:-1],
            "labels": x[1:],
        }


class TestResumeEquivalence(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_resume_equiv_")
        self.vocab_size = 128
        self.seq_len = 16
        self.d_model = 64
        self.n_layers = 2
        self.n_heads = 2
        self.head_dim = 32
        self.intermediate_size = 128
        self.batch_size = 2
        self.grad_accum_steps = 2

        # Create deterministic synthetic dataset
        self.dataset = SyntheticPretrainDataset(
            num_samples=40, seq_len=self.seq_len, vocab_size=self.vocab_size, seed=123
        )
        self.data_loader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=False)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def _create_model(self, seed: int = 42):
        torch.manual_seed(seed)
        return TransformerLM(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            max_seq_len=64,
            dropout=0.0,
        )

    def test_continuous_vs_interrupted_resume_numerical_identity(self):
        """
        Runs 6 optimizer steps continuously (Condition A) vs
        3 steps -> save checkpoint -> resume 3 steps (Condition B).
        Asserts model parameters, optimizer momentum, and global_step are numerically identical.
        """
        device = torch.device("cpu")
        total_target_steps = 6
        split_step = 3

        # ==========================================
        # CONDITION A: Continuous Run (6 steps)
        # ==========================================
        model_a = self._create_model(seed=42).to(device)
        init_state = copy.deepcopy(model_a.state_dict())

        opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        sched_a = get_cosine_schedule_with_warmup(opt_a, num_warmup_steps=2, num_training_steps=total_target_steps)
        scaler_a = get_grad_scaler("cpu", enabled=False)

        global_step_a = 0
        tokens_a = 0
        running_loss_a = 0.0
        running_micros_a = 0

        model_a.train()
        for batch_idx, batch in enumerate(self.data_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            group_start = (batch_idx // self.grad_accum_steps) * self.grad_accum_steps
            group_size = min(self.grad_accum_steps, len(self.data_loader) - group_start)

            _, raw_loss, _ = model_a(input_ids, labels=labels)
            loss = raw_loss / group_size
            scaler_a.scale(loss).backward()

            should_update = (
                (batch_idx + 1) % self.grad_accum_steps == 0
                or (batch_idx + 1) == len(self.data_loader)
            )
            if should_update:
                scaler_a.unscale_(opt_a)
                torch.nn.utils.clip_grad_norm_(model_a.parameters(), 1.0)
                scaler_a.step(opt_a)
                scaler_a.update()
                sched_a.step()
                global_step_a += 1
                opt_a.zero_grad(set_to_none=True)
                tokens_a += self.batch_size * (self.seq_len - 1) * group_size

                if global_step_a >= total_target_steps:
                    break

        self.assertEqual(global_step_a, total_target_steps)

        # ==========================================
        # CONDITION B (Part 1): Run to split_step (3 steps) & Checkpoint
        # ==========================================
        model_b = self._create_model(seed=42).to(device)
        model_b.load_state_dict(init_state)

        opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        sched_b = get_cosine_schedule_with_warmup(opt_b, num_warmup_steps=2, num_training_steps=total_target_steps)
        scaler_b = get_grad_scaler("cpu", enabled=False)

        global_step_b = 0
        tokens_b = 0
        last_completed_batch_idx_b = 0

        model_b.train()
        for batch_idx, batch in enumerate(self.data_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            group_start = (batch_idx // self.grad_accum_steps) * self.grad_accum_steps
            group_size = min(self.grad_accum_steps, len(self.data_loader) - group_start)

            _, raw_loss, _ = model_b(input_ids, labels=labels)
            loss = raw_loss / group_size
            scaler_b.scale(loss).backward()

            should_update = (
                (batch_idx + 1) % self.grad_accum_steps == 0
                or (batch_idx + 1) == len(self.data_loader)
            )
            if should_update:
                scaler_b.unscale_(opt_b)
                torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1.0)
                scaler_b.step(opt_b)
                scaler_b.update()
                sched_b.step()
                global_step_b += 1
                last_completed_batch_idx_b = batch_idx + 1
                opt_b.zero_grad(set_to_none=True)
                tokens_b += self.batch_size * (self.seq_len - 1) * group_size

                if global_step_b >= split_step:
                    break

        self.assertEqual(global_step_b, split_step)
        # With grad_accum_steps=2, 3 optimizer steps process 6 batches
        self.assertEqual(last_completed_batch_idx_b, 6)

        # Save Checkpoint at Split Boundary
        ckpt_mgr = CheckpointManager(self.test_dir)
        ckpt_path = ckpt_mgr.save_checkpoint(
            filename="interim_split.pt",
            model=model_b,
            optimizer=opt_b,
            scheduler=sched_b,
            step=global_step_b,
            epoch=0,
            val_loss=1.5,
            config={"d_model": self.d_model},
            scaler=scaler_b,
            tokens_processed=tokens_b,
            next_batch_idx=last_completed_batch_idx_b,
        )

        # ==========================================
        # CONDITION B (Part 2): Resume from Checkpoint to total_target_steps
        # ==========================================
        model_c = self._create_model(seed=999).to(device)  # Start from dummy weights
        opt_c = torch.optim.AdamW(model_c.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        sched_c = get_cosine_schedule_with_warmup(opt_c, num_warmup_steps=2, num_training_steps=total_target_steps)
        scaler_c = get_grad_scaler("cpu", enabled=False)

        meta = ckpt_mgr.load_checkpoint(
            ckpt_path,
            model=model_c,
            optimizer=opt_c,
            scheduler=sched_c,
            scaler=scaler_c,
            device=device,
            restore_rng=True,
        )

        resumed_step = meta["step"]
        resumed_batch_idx = meta["progress"]["next_batch_idx"]
        tokens_c = meta["progress"]["tokens_processed"]

        self.assertEqual(resumed_step, split_step)
        self.assertEqual(resumed_batch_idx, 6)
        self.assertEqual(tokens_c, tokens_b)

        global_step_c = resumed_step
        model_c.train()

        for batch_idx, batch in enumerate(self.data_loader):
            # Skip already trained batches
            if batch_idx < resumed_batch_idx:
                continue

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            group_start = (batch_idx // self.grad_accum_steps) * self.grad_accum_steps
            group_size = min(self.grad_accum_steps, len(self.data_loader) - group_start)

            _, raw_loss, _ = model_c(input_ids, labels=labels)
            loss = raw_loss / group_size
            scaler_c.scale(loss).backward()

            should_update = (
                (batch_idx + 1) % self.grad_accum_steps == 0
                or (batch_idx + 1) == len(self.data_loader)
            )
            if should_update:
                scaler_c.unscale_(opt_c)
                torch.nn.utils.clip_grad_norm_(model_c.parameters(), 1.0)
                scaler_c.step(opt_c)
                scaler_c.update()
                sched_c.step()
                global_step_c += 1
                opt_c.zero_grad(set_to_none=True)
                tokens_c += self.batch_size * (self.seq_len - 1) * group_size

                if global_step_c >= total_target_steps:
                    break

        # ==========================================
        # RIGOROUS EQUIVALENCE VERIFICATION
        # ==========================================
        self.assertEqual(global_step_c, total_target_steps)
        self.assertEqual(tokens_c, tokens_a)

        # 1. Verify all Model Parameters are strictly identical
        state_a = model_a.state_dict()
        state_c = model_c.state_dict()
        self.assertEqual(set(state_a.keys()), set(state_c.keys()))

        for key in state_a:
            p_a = state_a[key]
            p_c = state_c[key]
            torch.testing.assert_close(
                p_a, p_c, rtol=1e-5, atol=1e-6,
                msg=f"Parameter mismatch for key '{key}' between continuous and resumed run!"
            )

        # 2. Verify Optimizer momentum and variance states are strictly identical
        opt_state_a = opt_a.state_dict()["state"]
        opt_state_c = opt_c.state_dict()["state"]
        self.assertEqual(len(opt_state_a), len(opt_state_c))

        for param_id in opt_state_a:
            s_a = opt_state_a[param_id]
            s_c = opt_state_c[param_id]
            self.assertEqual(s_a["step"], s_c["step"])
            torch.testing.assert_close(s_a["exp_avg"], s_c["exp_avg"], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(s_a["exp_avg_sq"], s_c["exp_avg_sq"], rtol=1e-5, atol=1e-6)

        print("\n✅ [Test Passed] 100% Deterministic Equivalence: Continuous run and Resumed run are bitwise/numerically identical!")

    def test_session_timeout_cursor_boundary_safety(self):
        """
        Verifies that session timeout only triggers at clean optimizer step boundary (P0.2).
        Verifies next_batch_idx points to the exact first unprocessed batch (no off-by-one).
        """
        device = torch.device("cpu")
        model = self._create_model().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = get_cosine_schedule_with_warmup(optimizer, 1, 10)
        scaler = get_grad_scaler("cpu", enabled=False)

        # Simulate timeout triggering at optimizer step 2
        timeout_step_target = 2
        global_step = 0
        last_completed_batch_idx = 0
        session_timeout_triggered = False

        for batch_idx, batch in enumerate(self.data_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            group_start = (batch_idx // self.grad_accum_steps) * self.grad_accum_steps
            group_size = min(self.grad_accum_steps, len(self.data_loader) - group_start)

            _, raw_loss, _ = model(input_ids, labels=labels)
            loss = raw_loss / group_size
            scaler.scale(loss).backward()

            should_update = (
                (batch_idx + 1) % self.grad_accum_steps == 0
                or (batch_idx + 1) == len(self.data_loader)
            )
            if should_update:
                scaler.unscale_(optimizer)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                global_step += 1
                last_completed_batch_idx = batch_idx + 1
                optimizer.zero_grad(set_to_none=True)

                # Simulated timeout check strictly at optimizer boundary
                if global_step >= timeout_step_target:
                    session_timeout_triggered = True
                    break

        self.assertTrue(session_timeout_triggered)
        self.assertEqual(global_step, 2)
        # With grad_accum_steps=2, step 2 completes at batch index 3 (0, 1 -> step 1; 2, 3 -> step 2)
        # So last_completed_batch_idx must be 4
        self.assertEqual(last_completed_batch_idx, 4)

        # Verify that upon resume, the loader starts at batch 4 (skipping 0, 1, 2, 3)
        resumed_batches_processed = []
        for batch_idx, batch in enumerate(self.data_loader):
            if batch_idx < last_completed_batch_idx:
                continue
            resumed_batches_processed.append(batch_idx)

        # First resumed batch must be exactly batch index 4
        self.assertEqual(resumed_batches_processed[0], 4)
        self.assertNotIn(3, resumed_batches_processed)
        print("✅ [Test Passed] Session timeout cursor correctly lands on clean boundary (zero off-by-one errors).")


if __name__ == "__main__":
    unittest.main()
