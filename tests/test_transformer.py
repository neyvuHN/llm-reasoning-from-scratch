"""
Comprehensive Test Suite for Decoder-Only Transformer (Phase 3).

Strict Verification:
1. Shape Correctness: Checks output tensor dimensions across RMSNorm, RoPE, SwiGLU, Attention, and full Transformer.
2. Causality / No Future Information Leakage:
   - Modifying a token at position T_last does NOT alter the model's logits at any position t < T_last.
3. Gradient Flow & Non-Zero Backprop:
   - Verifies gradients flow cleanly through all parameters (including tied embeddings/LM Head) without NaN/Inf.
4. Overfit Single Batch (Sanity Check):
   - Overfits a micro-batch of data; verifies cross-entropy loss drops sharply towards zero.
5. Checkpoint Save & Restore Equivalence:
   - Verifies numerical output equivalence before and after saving/loading checkpoint.
"""

import os
import shutil
import tempfile
import unittest

import torch
import torch.nn.functional as F

from src.model.rmsnorm import RMSNorm
from src.model.swiglu import SwiGLU
from src.model.rope import precompute_rope_freqs_cis, apply_rope
from src.model.attention import CausalSelfAttention
from src.model.decoder import TransformerBlock
from src.model.transformer import TransformerLM
from src.training.checkpoint import CheckpointManager


class TestTransformerFromScratch(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        self.vocab_size = 512
        self.d_model = 128
        self.n_layers = 2
        self.n_heads = 4
        self.head_dim = 32
        self.intermediate_size = 384
        self.max_seq_len = 256

        self.model = TransformerLM(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            max_seq_len=self.max_seq_len,
            weight_tying=True,
        )

    def test_module_shapes(self):
        """Test output shapes of individual sub-modules."""
        B, T = 2, 16
        x = torch.randn(B, T, self.d_model)

        # 1. RMSNorm
        norm = RMSNorm(self.d_model)
        self.assertEqual(norm(x).shape, (B, T, self.d_model))

        # 2. SwiGLU
        ffn = SwiGLU(self.d_model, self.intermediate_size)
        self.assertEqual(ffn(x).shape, (B, T, self.d_model))

        # 3. RoPE
        freqs_cis = precompute_rope_freqs_cis(self.head_dim, self.max_seq_len)
        q = torch.randn(B, self.n_heads, T, self.head_dim)
        q_rot = apply_rope(q, freqs_cis, start_pos=0)
        self.assertEqual(q_rot.shape, (B, self.n_heads, T, self.head_dim))

        # 4. Causal Attention
        attn = CausalSelfAttention(self.d_model, self.n_heads, self.head_dim, max_seq_len=self.max_seq_len)
        attn_out, _ = attn(x, freqs_cis=freqs_cis)
        self.assertEqual(attn_out.shape, (B, T, self.d_model))

        # 5. Full TransformerLM
        input_ids = torch.randint(0, self.vocab_size, (B, T))
        logits, loss, _ = self.model(input_ids, labels=input_ids)
        self.assertEqual(logits.shape, (B, T, self.vocab_size))
        self.assertIsNotNone(loss)
        self.assertGreater(loss.item(), 0.0)

    def test_no_future_leakage_causality(self):
        """
        No-Future-Leakage Test:
        Modifying the final token at position T-1 must NOT change the logits
        at any prior position 0..T-2.
        """
        self.model.eval()
        seq_len = 10
        # Create input sequence A
        seq_a = torch.randint(0, self.vocab_size, (1, seq_len))
        # Create input sequence B identical to A except for the very last token
        seq_b = seq_a.clone()
        seq_b[0, -1] = (seq_a[0, -1] + 1) % self.vocab_size

        with torch.no_grad():
            logits_a, _, _ = self.model(seq_a)
            logits_b, _, _ = self.model(seq_b)

        # Logits at positions 0..T-2 MUST be strictly identical
        diff = torch.max(torch.abs(logits_a[:, :-1, :] - logits_b[:, :-1, :]))
        self.assertAlmostEqual(
            diff.item(), 0.0, places=5, msg="Causality violated: Past logits changed when future token was altered!"
        )

        # Logits at the altered position T-1 SHOULD differ
        last_diff = torch.max(torch.abs(logits_a[:, -1, :] - logits_b[:, -1, :]))
        self.assertGreater(last_diff.item(), 1e-4)

    def test_gradient_flow_and_non_zero(self):
        """Verifies clean backward pass with non-zero and finite gradients across all parameters."""
        self.model.train()
        input_ids = torch.randint(0, self.vocab_size, (2, 20))
        labels = input_ids.clone()

        _, loss, _ = self.model(input_ids, labels=labels)
        loss.backward()

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient for {name} is None!")
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN in gradient for {name}!")
                self.assertFalse(torch.isinf(param.grad).any(), f"Inf in gradient for {name}!")
                self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Zero gradient for {name}!")

    def test_overfit_single_batch(self):
        """
        Sanity Check: Overfit on a single batch.
        Loss must decrease significantly (by at least 60%) within 40 gradient steps.
        """
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        input_ids = torch.randint(0, self.vocab_size, (2, 16))
        labels = input_ids.clone()

        initial_loss = None
        final_loss = None

        for step in range(40):
            optimizer.zero_grad()
            _, loss, _ = self.model(input_ids, labels=labels)
            if step == 0:
                initial_loss = loss.item()
            loss.backward()
            optimizer.step()
            final_loss = loss.item()

        self.assertLess(final_loss, initial_loss * 0.4, "Model failed to overfit single batch!")

    def test_checkpoint_save_and_restore_equivalence(self):
        """Verifies numerical output equivalence after checkpoint save/load."""
        self.model.eval()
        input_ids = torch.randint(0, self.vocab_size, (1, 12))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        with torch.no_grad():
            orig_logits, _, _ = self.model(input_ids)

        temp_dir = tempfile.mkdtemp()
        try:
            ckpt_mgr = CheckpointManager(temp_dir)
            ckpt_path = ckpt_mgr.save_checkpoint(
                filename="test_ckpt.pt",
                model=self.model,
                optimizer=optimizer,
                scheduler=None,
                step=10,
                epoch=1,
                val_loss=1.23,
                config={"d_model": self.d_model},
            )

            # Create a fresh model instance with identical hyperparams
            fresh_model = TransformerLM(
                vocab_size=self.vocab_size,
                d_model=self.d_model,
                n_layers=self.n_layers,
                n_heads=self.n_heads,
                head_dim=self.head_dim,
                intermediate_size=self.intermediate_size,
                max_seq_len=self.max_seq_len,
                weight_tying=True,
            )
            fresh_model.eval()

            # Load weights
            ckpt_mgr.load_checkpoint(ckpt_path, model=fresh_model)

            with torch.no_grad():
                restored_logits, _, _ = fresh_model(input_ids)

            diff = torch.max(torch.abs(orig_logits - restored_logits))
            self.assertAlmostEqual(diff.item(), 0.0, places=5, msg="Loaded model output differs from original!")
        finally:
            shutil.rmtree(temp_dir)

    def test_kv_cache_contracts_and_validation(self):
        """Validates KV Cache contracts: start_pos alignment, shape matching, and use_cache flag."""
        attn = CausalSelfAttention(self.d_model, self.n_heads, self.head_dim, max_seq_len=self.max_seq_len)
        freqs_cis = precompute_rope_freqs_cis(self.head_dim, self.max_seq_len)
        B, T = 2, 4
        x = torch.randn(B, T, self.d_model)

        # 1. Non-zero start_pos without cache must raise ValueError
        with self.assertRaises(ValueError) as ctx:
            attn(x, freqs_cis=freqs_cis, start_pos=5, kv_cache=None)
        self.assertIn("Non-zero start_pos", str(ctx.exception))

        # 2. KV cache provided but use_cache=False must raise ValueError
        dummy_k = torch.randn(B, self.n_heads, 5, self.head_dim)
        dummy_v = torch.randn(B, self.n_heads, 5, self.head_dim)
        with self.assertRaises(ValueError) as ctx:
            attn(x, freqs_cis=freqs_cis, start_pos=5, kv_cache=(dummy_k, dummy_v), use_cache=False)
        self.assertIn("use_cache=True", str(ctx.exception))

        # 3. Cache length mismatch with start_pos must raise ValueError
        with self.assertRaises(ValueError) as ctx:
            attn(x, freqs_cis=freqs_cis, start_pos=10, kv_cache=(dummy_k, dummy_v), use_cache=True)
        self.assertIn("does not match start_pos", str(ctx.exception))

        # 4. K/V shape mismatch must raise ValueError
        mismatched_v = torch.randn(B, self.n_heads, 3, self.head_dim)
        with self.assertRaises(ValueError) as ctx:
            attn(x, freqs_cis=freqs_cis, start_pos=5, kv_cache=(dummy_k, mismatched_v), use_cache=True)
        self.assertIn("shapes must match", str(ctx.exception))

        # 5. Valid cache call succeeds and appends tokens
        out, new_cache = attn(x, freqs_cis=freqs_cis, start_pos=5, kv_cache=(dummy_k, dummy_v), use_cache=True)
        self.assertIsNotNone(new_cache)
        self.assertEqual(new_cache[0].shape, (B, self.n_heads, 5 + T, self.head_dim))
        self.assertEqual(new_cache[1].shape, (B, self.n_heads, 5 + T, self.head_dim))

    def test_contract_a_pretrain_dataset(self):
        """Verifies Contract A: PretrainDataset yields identical input_ids and labels for causal LM."""
        from src.data.dataset import PretrainDataset
        token_ids = list(range(100, 200))
        dataset = PretrainDataset(token_ids, seq_len=16)
        sample = dataset[0]
        self.assertTrue(torch.equal(sample["input_ids"], sample["labels"]))

    def test_all_masked_labels_loss_guard(self):
        """Verifies loss computation does not return NaN when all shifted labels are -100."""
        input_ids = torch.randint(0, self.vocab_size, (2, 8))
        all_masked_labels = torch.full_like(input_ids, -100)
        _, loss, _ = self.model(input_ids, labels=all_masked_labels)
        self.assertIsNotNone(loss)
        self.assertFalse(torch.isnan(loss).item())
        self.assertEqual(loss.item(), 0.0)

    def test_weight_tying_identity(self):
        """Verifies tied weights between lm_head and tok_embeddings share identical tensor memory."""
        self.assertIs(self.model.lm_head.weight, self.model.tok_embeddings.weight)

    def test_cosine_scheduler_bounded_decay(self):
        """Verifies cosine scheduler stays bounded at min_lr_ratio and never oscillates back up."""
        from src.training.pretrain import get_cosine_schedule_with_warmup
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=10, num_training_steps=100, min_lr_ratio=0.1)

        # Step up to warmup peak
        for _ in range(10):
            optimizer.step()
            scheduler.step()
        peak_lr = scheduler.get_last_lr()[0]
        self.assertAlmostEqual(peak_lr, 1e-3, places=5)

        # Step past end of training steps (e.g. step 150)
        for _ in range(100):
            optimizer.step()
            scheduler.step()
        decayed_lr = scheduler.get_last_lr()[0]
        self.assertAlmostEqual(decayed_lr, 1e-4, places=5)  # min_lr_ratio * 1e-3

        # Step even further past 200: must remain at 1e-4, NOT oscillate back up
        for _ in range(50):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(scheduler.get_last_lr()[0], 1e-4, places=5)

    def test_checkpoint_rng_isolation_and_cpu_type(self):
        """Verifies restore_rng=False preserves caller RNG and RNG state is safely converted to CPU ByteTensor."""
        temp_dir = tempfile.mkdtemp()
        try:
            ckpt_mgr = CheckpointManager(temp_dir)
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

            # Set a specific RNG state and save
            torch.manual_seed(999)
            saved_rng = torch.get_rng_state()

            ckpt_path = ckpt_mgr.save_checkpoint(
                filename="rng_test.pt",
                model=self.model,
                optimizer=optimizer,
                scheduler=None,
                step=1,
                epoch=0,
                val_loss=1.0,
                config={},
            )

            fresh_model = TransformerLM(
                vocab_size=self.vocab_size, d_model=self.d_model, n_layers=self.n_layers,
                n_heads=self.n_heads, head_dim=self.head_dim, intermediate_size=self.intermediate_size,
                max_seq_len=self.max_seq_len,
            )

            # 1. Load with restore_rng=False: current RNG state must NOT be altered!
            torch.manual_seed(12345)
            rng_before_load = torch.get_rng_state()
            ckpt_mgr.load_checkpoint(ckpt_path, model=fresh_model, restore_rng=False)
            rng_after_load = torch.get_rng_state()

            self.assertTrue(torch.equal(rng_before_load, rng_after_load),
                            msg="restore_rng=False altered caller RNG state!")

            # 2. Load with restore_rng=True: RNG must match the saved RNG state!
            ckpt_mgr.load_checkpoint(ckpt_path, model=fresh_model, restore_rng=True)
            rng_restored = torch.get_rng_state()
            self.assertTrue(torch.equal(saved_rng, rng_restored),
                            msg="restore_rng=True failed to restore exact RNG state!")
        finally:
            shutil.rmtree(temp_dir)

    def test_checkpoint_save_weights_only(self):
        """Verifies save_weights_only saves a lightweight checkpoint without optimizer states."""
        temp_dir = tempfile.mkdtemp()
        try:
            ckpt_mgr = CheckpointManager(temp_dir)
            weights_path = ckpt_mgr.save_weights_only(
                filename="m0_weights.pt",
                model=self.model,
                config={"d_model": self.d_model},
                extra_meta={"stage": "m0_200k"},
            )

            loaded = torch.load(weights_path, map_location="cpu")
            self.assertIn("model_state_dict", loaded)
            self.assertNotIn("optimizer_state_dict", loaded)
            self.assertNotIn("scheduler_state_dict", loaded)
            self.assertEqual(loaded["extra_meta"]["stage"], "m0_200k")

            # Verify it loads into a fresh model cleanly
            fresh_model = TransformerLM(
                vocab_size=self.vocab_size, d_model=self.d_model, n_layers=self.n_layers,
                n_heads=self.n_heads, head_dim=self.head_dim, intermediate_size=self.intermediate_size,
                max_seq_len=self.max_seq_len,
            )
            ckpt_mgr.load_checkpoint(weights_path, model=fresh_model, restore_rng=False)
        finally:
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    unittest.main()
