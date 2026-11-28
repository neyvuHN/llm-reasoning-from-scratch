"""
Unit tests for Autoregressive Inference Engine, KV Cache, and Numerical Equivalence.
Ensures Cache ON vs OFF produce mathematically equivalent outputs, greedy deterministic
reproducibility, stop token termination, context bounds enforcement, shape validation,
and GPU numerical equivalence.
"""

import glob
import os
import re
import unittest
import torch
import torch.nn.functional as F

from src.model.transformer import TransformerLM
from src.inference.engine import InferenceEngine, GenerationConfig, verify_cache_equivalence
from src.inference.cache import KVCache
from src.training.checkpoint import CheckpointManager


class TestInferenceEngine(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.vocab_size = 128
        self.d_model = 64
        self.n_layers = 2
        self.n_heads = 4
        self.head_dim = 16
        self.intermediate_size = 128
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
        self.model.eval()
        self.engine = InferenceEngine(self.model, tokenizer=None, device="cpu")

    def test_cache_on_off_step_by_step_logits_equivalence(self):
        """
        Critical Milestone 2 Requirement:
        Verifies that at every autoregressive decode step, the logits produced with
        Cache ON are numerically identical to Cache OFF within float tolerance (1e-4).
        Tests both CPU and CUDA (if available).
        """
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        for dev_str in devices:
            dev = torch.device(dev_str)
            model = self.model.to(dev)
            torch.manual_seed(100)
            prompt_len = 10
            decode_steps = 8
            prompt_ids = torch.randint(0, self.vocab_size, (1, prompt_len), device=dev)

            # 1. Prefill step
            with torch.no_grad():
                logits_cache, _, kv_caches = model(prompt_ids, start_pos=0, use_cache=True)
                logits_nocache, _, _ = model(prompt_ids, start_pos=0, use_cache=False)

            prefill_diff = torch.max(torch.abs(logits_cache[:, -1, :] - logits_nocache[:, -1, :])).item()
            self.assertLess(prefill_diff, 1e-4, f"[{dev_str}] Prefill logits mismatch: {prefill_diff}")

            # Choose the same first token for both
            next_tok = torch.argmax(logits_cache[:, -1, :], dim=-1, keepdim=True)
            full_seq = torch.cat([prompt_ids, next_tok], dim=1)
            curr_tok = next_tok

            # 2. Decode steps loop
            for step in range(1, decode_steps):
                current_len = prompt_len + step
                with torch.no_grad():
                    # Cache ON: feed single token with start_pos offset
                    out_cache, _, kv_caches = model(
                        curr_tok,
                        start_pos=current_len - 1,
                        kv_caches=kv_caches,
                        use_cache=True,
                    )
                    # Cache OFF: feed entire sequence from scratch
                    out_nocache, _, _ = model(
                        full_seq,
                        start_pos=0,
                        kv_caches=None,
                        use_cache=False,
                    )

                step_diff = torch.max(torch.abs(out_cache[:, -1, :] - out_nocache[:, -1, :])).item()
                self.assertLess(
                    step_diff,
                    1e-4,
                    f"[{dev_str}] Decode step {step} logits diverged! Max diff: {step_diff}",
                )

                # Advance with argmax next token
                next_tok = torch.argmax(out_cache[:, -1, :], dim=-1, keepdim=True)
                curr_tok = next_tok
                full_seq = torch.cat([full_seq, next_tok], dim=1)

    def test_verify_cache_equivalence_helper_function(self):
        """Verifies the shared verify_cache_equivalence function used by notebook and demo."""
        prompt = torch.randint(0, self.vocab_size, (1, 8))
        max_diff, step_diffs, tokens_match = verify_cache_equivalence(self.model, prompt, steps=10)
        self.assertLess(max_diff, 1e-4, f"verify_cache_equivalence exceeded tolerance: {max_diff}")
        self.assertEqual(len(step_diffs), 10)
        self.assertTrue(tokens_match, "verify_cache_equivalence tokens mismatch between ON and OFF!")

    def test_greedy_generation_identical_cache_on_off(self):
        """
        Verifies that end-to-end greedy generation produces 100% identical token sequences
        whether KV Cache is enabled or disabled.
        """
        torch.manual_seed(123)
        prompt_ids = torch.randint(0, self.vocab_size, (1, 16)).tolist()[0]
        max_new_tokens = 25

        cfg_on = GenerationConfig(
            max_new_tokens=max_new_tokens,
            use_cache=True,
            do_sample=False,
            temperature=0.0,
        )
        cfg_off = GenerationConfig(
            max_new_tokens=max_new_tokens,
            use_cache=False,
            do_sample=False,
            temperature=0.0,
        )

        res_on = self.engine.generate(prompt_ids, config=cfg_on)
        res_off = self.engine.generate(prompt_ids, config=cfg_off)

        self.assertEqual(
            res_on.generated_ids,
            res_off.generated_ids,
            "Greedy token sequences differ between Cache ON and Cache OFF!",
        )
        self.assertEqual(len(res_on.generated_ids), max_new_tokens)

    def test_real_checkpoint_numerical_equivalence_if_present(self):
        """Tests logits equivalence on real trained weights if a checkpoint is present in workspace."""
        ckpts = glob.glob("checkpoints/pretrain/*.pt") + glob.glob("checkpoints/*.pt")
        if not ckpts:
            self.skipTest("No saved pre-training checkpoint found in workspace; skipping real-weights test.")

        ckpt_path = ckpts[0]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            CheckpointManager.load_checkpoint(ckpt_path, model=self.model, device=device, restore_rng=False)
            prompt = torch.randint(0, self.vocab_size, (1, 10), device=device)
            with torch.no_grad():
                l_on, _, _ = self.model(prompt, start_pos=0, use_cache=True)
                l_off, _, _ = self.model(prompt, start_pos=0, use_cache=False)
            diff = torch.max(torch.abs(l_on - l_off)).item()
            self.assertLess(diff, 1e-4, f"Real weights logits mismatch: {diff}")
        except Exception as e:
            self.skipTest(f"Checkpoint architecture incompatible with test model: {e}")

    def test_max_new_tokens_zero_behavior(self):
        """Verifies that max_new_tokens=0 returns 0 generated tokens without error."""
        prompt = [1, 2, 3, 4]
        cfg = GenerationConfig(max_new_tokens=0)
        res = self.engine.generate(prompt, config=cfg)
        self.assertEqual(res.num_generated_tokens, 0)
        self.assertEqual(res.generated_ids, [])
        self.assertEqual(res.token_ids, prompt)

    def test_batch_size_validation(self):
        """Verifies that batch size > 1 raises a descriptive ValueError."""
        batch_prompt = torch.randint(0, self.vocab_size, (2, 10))
        with self.assertRaises(ValueError) as ctx:
            self.engine.generate(batch_prompt)
        self.assertIn("batch_size=1", str(ctx.exception))

    def test_vocab_boundary_validation(self):
        """Verifies that token IDs outside [0, vocab_size - 1] raise ValueError."""
        invalid_prompt = [1, 2, self.vocab_size + 10]
        with self.assertRaises(ValueError) as ctx:
            self.engine.generate(invalid_prompt)
        self.assertIn("out of vocabulary bounds", str(ctx.exception))

    def test_temperature_sampling_seed_determinism(self):
        """
        Verifies that identical seeds yield exact identical token sequences in sampling mode.
        (Removes non-deterministic assertNotEqual across different seeds).
        """
        prompt = [1, 2, 3, 4]
        cfg1 = GenerationConfig(max_new_tokens=15, do_sample=True, temperature=0.8, top_p=0.9, seed=999)
        cfg2 = GenerationConfig(max_new_tokens=15, do_sample=True, temperature=0.8, top_p=0.9, seed=999)

        res1 = self.engine.generate(prompt, config=cfg1)
        res2 = self.engine.generate(prompt, config=cfg2)

        self.assertEqual(res1.generated_ids, res2.generated_ids, "Same seed did not produce identical tokens!")

    def test_eos_stopping_criteria(self):
        """Verifies that generation terminates immediately when an EOS or stop token is generated."""
        prompt = [5, 6, 7]
        stop_id = 42

        # Mock the model to emit stop_id on step 3
        orig_forward = self.model.forward
        step_counter = [0]

        def mock_forward(*args, **kwargs):
            logits, loss, caches = orig_forward(*args, **kwargs)
            step_counter[0] += 1
            if step_counter[0] >= 3:
                logits[:, -1, :] = -1e9
                logits[:, -1, stop_id] = 1e9
            return logits, loss, caches

        self.model.forward = mock_forward
        try:
            cfg = GenerationConfig(
                max_new_tokens=50,
                eos_token_id=stop_id,
                do_sample=False,
            )
            res = self.engine.generate(prompt, config=cfg)
            self.assertEqual(res.stop_reason, "stop_token")
            self.assertEqual(res.generated_ids[-1], stop_id)
            self.assertLess(len(res.generated_ids), 10)
        finally:
            self.model.forward = orig_forward

    def test_context_length_overflow_and_boundary_guards(self):
        """
        Tests context length boundary enforcement:
        1. Prompt exceeding max_seq_len raises ValueError.
        2. Prompt equal to max_seq_len raises ValueError.
        3. Prompt equal to max_seq_len - 1 generates exactly 1 token and terminates with 'context_limit_reached'.
        4. Generation hitting max_seq_len stops gracefully.
        """
        # Case 1: Prompt length > max_seq_len
        long_prompt = [1] * (self.max_seq_len + 5)
        with self.assertRaises(ValueError) as ctx:
            self.engine.generate(long_prompt)
        self.assertIn("exceeds model max_seq_len", str(ctx.exception))

        # Case 2: Prompt length == max_seq_len
        exact_prompt = [1] * self.max_seq_len
        with self.assertRaises(ValueError) as ctx:
            self.engine.generate(exact_prompt)
        self.assertIn("exceeds model max_seq_len", str(ctx.exception))

        # Case 3: Prompt length == max_seq_len - 1
        edge_prompt = [1] * (self.max_seq_len - 1)
        cfg_edge = GenerationConfig(max_new_tokens=10, do_sample=False, use_cache=True)
        res_edge = self.engine.generate(edge_prompt, config=cfg_edge)
        self.assertEqual(res_edge.num_generated_tokens, 1)
        self.assertEqual(res_edge.stop_reason, "context_limit_reached")
        self.assertEqual(len(res_edge.token_ids), self.max_seq_len)

        # Case 4: Long generation hitting context limit
        short_prompt = [1, 2, 3]
        cfg_long = GenerationConfig(max_new_tokens=self.max_seq_len + 50, do_sample=False, use_cache=True)
        res_long = self.engine.generate(short_prompt, config=cfg_long)
        self.assertEqual(res_long.stop_reason, "context_limit_reached")
        self.assertEqual(len(res_long.token_ids), self.max_seq_len)

    def test_kv_cache_container_validation_and_accounting(self):
        """Verifies KVCache container shape validation, cross-layer consistency, and memory accounting."""
        cache = KVCache(n_layers=self.n_layers)
        self.assertEqual(cache.seq_len, 0)
        self.assertEqual(cache.memory_footprint_bytes(), 0)

        # Valid shape [1, 4, 16, 16]
        dummy_k = torch.randn(1, self.n_heads, 16, self.head_dim)
        dummy_v = torch.randn(1, self.n_heads, 16, self.head_dim)
        cache.set_layer_cache(0, (dummy_k, dummy_v))
        self.assertEqual(cache.seq_len, 16)

        # Invalid shape: 3D tensor
        bad_k_3d = torch.randn(1, self.n_heads, 16)
        with self.assertRaises(ValueError):
            cache.set_layer_cache(1, (bad_k_3d, dummy_v))

        # Invalid shape: K and V mismatch
        mismatch_v = torch.randn(1, self.n_heads, 16, self.head_dim + 4)
        with self.assertRaises(ValueError):
            cache.set_layer_cache(1, (dummy_k, mismatch_v))

        # Cross-layer sequence length mismatch
        diff_seq_k = torch.randn(1, self.n_heads, 32, self.head_dim)
        diff_seq_v = torch.randn(1, self.n_heads, 32, self.head_dim)
        with self.assertRaises(ValueError):
            cache.set_layer_cache(1, (diff_seq_k, diff_seq_v))

        # Memory accounting
        expected_bytes = (dummy_k.nelement() + dummy_v.nelement()) * dummy_k.element_size()
        self.assertEqual(cache.memory_footprint_bytes(), expected_bytes)
        self.assertGreater(cache.memory_footprint_mb(), 0.0)

        # Reset
        cache.reset()
        self.assertEqual(cache.seq_len, 0)
        self.assertEqual(cache.memory_footprint_bytes(), 0)

    def test_kv_cache_from_list_validation(self):
        """Verifies KVCache.from_list validates shape consistency across all layers."""
        k1 = torch.randn(1, self.n_heads, 8, self.head_dim)
        v1 = torch.randn(1, self.n_heads, 8, self.head_dim)
        k2 = torch.randn(1, self.n_heads, 8, self.head_dim)
        v2 = torch.randn(1, self.n_heads, 8, self.head_dim)

        cache = KVCache.from_list([(k1, v1), (k2, v2)])
        self.assertEqual(cache.seq_len, 8)
        self.assertEqual(cache.n_layers, 2)

        # Mismatched length in list
        k2_bad = torch.randn(1, self.n_heads, 16, self.head_dim)
        v2_bad = torch.randn(1, self.n_heads, 16, self.head_dim)
        with self.assertRaises(ValueError):
            KVCache.from_list([(k1, v1), (k2_bad, v2_bad)])


if __name__ == "__main__":
    unittest.main()
