"""
Unit tests for Autoregressive Inference Engine, KV Cache, and Numerical Equivalence.
Ensures Cache ON vs OFF produce mathematically equivalent outputs, greedy deterministic
reproducibility, stop token termination, and context bounds enforcement.
"""

import unittest
import torch
import torch.nn.functional as F

from src.model.transformer import TransformerLM
from src.inference.engine import InferenceEngine, GenerationConfig
from src.inference.cache import KVCache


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
        """
        torch.manual_seed(100)
        prompt_len = 10
        decode_steps = 8
        prompt_ids = torch.randint(0, self.vocab_size, (1, prompt_len))

        # 1. Prefill step
        with torch.no_grad():
            logits_cache, _, kv_caches = self.model(prompt_ids, start_pos=0, use_cache=True)
            logits_nocache, _, _ = self.model(prompt_ids, start_pos=0, use_cache=False)

        prefill_diff = torch.max(torch.abs(logits_cache[:, -1, :] - logits_nocache[:, -1, :])).item()
        self.assertLess(prefill_diff, 1e-4, f"Prefill logits mismatch: {prefill_diff}")

        # Choose the same first token for both
        next_tok = torch.argmax(logits_cache[:, -1, :], dim=-1, keepdim=True)
        full_seq = torch.cat([prompt_ids, next_tok], dim=1)
        curr_tok = next_tok

        # 2. Decode steps loop
        for step in range(1, decode_steps):
            current_len = prompt_len + step
            with torch.no_grad():
                # Cache ON: feed single token with start_pos offset
                out_cache, _, kv_caches = self.model(
                    curr_tok,
                    start_pos=current_len - 1,
                    kv_caches=kv_caches,
                    use_cache=True,
                )
                # Cache OFF: feed entire sequence from scratch
                out_nocache, _, _ = self.model(
                    full_seq,
                    start_pos=0,
                    kv_caches=None,
                    use_cache=False,
                )

            step_diff = torch.max(torch.abs(out_cache[:, -1, :] - out_nocache[:, -1, :])).item()
            self.assertLess(
                step_diff,
                1e-4,
                f"Decode step {step} logits diverged! Max diff: {step_diff}",
            )

            # Advance with argmax next token
            next_tok = torch.argmax(out_cache[:, -1, :], dim=-1, keepdim=True)
            curr_tok = next_tok
            full_seq = torch.cat([full_seq, next_tok], dim=1)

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

    def test_temperature_sampling_seed_determinism(self):
        """Verifies that setting seed yields exact deterministic token sequences in sampling mode."""
        prompt = [1, 2, 3, 4]
        cfg1 = GenerationConfig(max_new_tokens=15, do_sample=True, temperature=0.8, top_p=0.9, seed=999)
        cfg2 = GenerationConfig(max_new_tokens=15, do_sample=True, temperature=0.8, top_p=0.9, seed=999)
        cfg3 = GenerationConfig(max_new_tokens=15, do_sample=True, temperature=0.8, top_p=0.9, seed=123)

        res1 = self.engine.generate(prompt, config=cfg1)
        res2 = self.engine.generate(prompt, config=cfg2)
        res3 = self.engine.generate(prompt, config=cfg3)

        self.assertEqual(res1.generated_ids, res2.generated_ids, "Same seed did not produce identical tokens!")
        self.assertNotEqual(res1.generated_ids, res3.generated_ids, "Different seed produced identical tokens unexpectedly!")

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
                # Force logits to strongly prefer stop_id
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

    def test_context_length_overflow_guard(self):
        """Verifies that prompt exceeding max_seq_len raises ValueError."""
        long_prompt = [1] * (self.max_seq_len + 5)
        with self.assertRaises(ValueError) as ctx:
            self.engine.generate(long_prompt)
        self.assertIn("exceeds model max_seq_len", str(ctx.exception))

    def test_kv_cache_container_memory_accounting(self):
        """Verifies KVCache container methods, sequence length updates, and memory accounting."""
        cache = KVCache(n_layers=self.n_layers)
        self.assertEqual(cache.seq_len, 0)
        self.assertEqual(cache.memory_footprint_bytes(), 0)

        dummy_k = torch.randn(1, self.n_heads, 16, self.head_dim)
        dummy_v = torch.randn(1, self.n_heads, 16, self.head_dim)
        cache.set_layer_cache(0, (dummy_k, dummy_v))

        self.assertEqual(cache.seq_len, 16)
        expected_bytes = (dummy_k.nelement() + dummy_v.nelement()) * dummy_k.element_size()
        self.assertEqual(cache.memory_footprint_bytes(), expected_bytes)
        self.assertGreater(cache.memory_footprint_mb(), 0.0)

        cache.reset()
        self.assertEqual(cache.seq_len, 0)
        self.assertEqual(cache.memory_footprint_bytes(), 0)


if __name__ == "__main__":
    unittest.main()
