"""
Unit tests for 90M Model Architecture and Configuration.
Verifies compliance with PLAN_90M_SCALING_EXECUTION.md:
- Exact parameter counting (~91.2M total, ~84.95M non-embedding).
- SwiGLU activation, RMSNorm with eps=1e-6, RoPE, weight tying.
- Forward pass, Contract A shifted loss, and backward gradient propagation.
"""

import os
import sys
import unittest
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.model.transformer import TransformerLM
from src.training.sft import parse_simple_yaml


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    try:
        import yaml
        return yaml.safe_load(content)
    except ImportError:
        return parse_simple_yaml(content)


class Test90MArchitecture(unittest.TestCase):
    def setUp(self):
        self.config_path = os.path.join(
            os.path.dirname(__file__), "..", "configs", "model_90m.yaml"
        )
        self.assertTrue(os.path.exists(self.config_path), f"Missing config file: {self.config_path}")
        self.config = load_config(self.config_path)

    def test_config_parameters_alignment(self):
        """Verifies configs/model_90m.yaml exactly matches the plan specification."""
        m_cfg = self.config["model"]
        self.assertEqual(m_cfg["vocab_size"], 8192)
        self.assertEqual(m_cfg["d_model"], 768)
        self.assertEqual(m_cfg["n_layers"], 12)
        self.assertEqual(m_cfg["n_heads"], 12)
        self.assertEqual(m_cfg["head_dim"], 64)
        self.assertEqual(m_cfg["intermediate_size"], 2048)
        self.assertEqual(m_cfg["max_seq_len"], 2304)
        self.assertEqual(m_cfg["ffn_type"], "swiglu")
        self.assertEqual(m_cfg["norm_type"], "rmsnorm")
        self.assertEqual(float(m_cfg["norm_eps"]), 1e-6)
        self.assertTrue(m_cfg["weight_tying"])

    def test_exact_90m_parameter_count(self):
        """Verifies exact parameter counts of the 90M model."""
        m_cfg = self.config["model"]
        model = TransformerLM(
            vocab_size=m_cfg["vocab_size"],
            d_model=m_cfg["d_model"],
            n_layers=m_cfg["n_layers"],
            n_heads=m_cfg["n_heads"],
            head_dim=m_cfg["head_dim"],
            intermediate_size=m_cfg["intermediate_size"],
            max_seq_len=m_cfg["max_seq_len"],
            norm_eps=float(m_cfg["norm_eps"]),
            dropout=0.0,
            rope_base=float(m_cfg["rope"]["base"]),
            weight_tying=m_cfg["weight_tying"],
        )

        counts = model.count_parameters()
        total_m = counts["total_parameters"] / 1e6
        non_emb_m = counts["non_embedding_parameters"] / 1e6

        # Expected: ~91.25M total, ~84.95M non-embedding
        self.assertAlmostEqual(total_m, 91.25, delta=0.5)
        self.assertAlmostEqual(non_emb_m, 84.95, delta=0.5)
        self.assertEqual(counts["total_parameters"], counts["trainable_parameters"])

        # Verify weight tying
        self.assertTrue(model.tok_embeddings.weight is model.lm_head.weight)

    def test_forward_pass_and_loss_backward(self):
        """Verifies forward pass and Contract A loss on a miniature 90M-style slice."""
        # Use smaller n_layers=2 for fast CPU testing
        model = TransformerLM(
            vocab_size=8192,
            d_model=768,
            n_layers=2,
            n_heads=12,
            head_dim=64,
            intermediate_size=2048,
            max_seq_len=2304,
            norm_eps=1e-6,
            weight_tying=True,
        )

        batch_size = 2
        seq_len = 32
        input_ids = torch.randint(0, 8192, (batch_size, seq_len))
        labels = input_ids.clone()
        # Mask half labels with -100
        labels[:, : seq_len // 2] = -100

        logits, loss, _ = model(input_ids, labels=labels)

        self.assertEqual(logits.shape, (batch_size, seq_len, 8192))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)

        # Test backward pass
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"Missing gradient for {name}")
                self.assertFalse(torch.isnan(p.grad).any(), f"NaN gradient in {name}")


if __name__ == "__main__":
    unittest.main()
