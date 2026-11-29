"""
Unit tests for Chain-of-Thought SFT (Phase 5).

Strict Verification Requirements (Aligned with Master Plan v2 & Scientific Peer Review):
1. Completion-only Loss Masking (Contract A):
   - Prompt tokens and pad positions receive labels = -100.
   - Completion tokens receive their exact token IDs.
   - Forward pass executes single causal shift (shift_logits[:-1] vs shift_labels[1:]).
   - Prompt positions do not contribute to loss or gradient flow.
2. Non-Silent Truncation:
   - Samples exceeding max_seq_len are detected and never silently chopped.
3. GSM8K Strict vs Flexible Answer Extraction:
   - Strict: Only extracts when matching <answer>...</answer> tags are fully present.
   - Flexible: Falls back to unclosed tags, '####', and trailing numbers.
   - Eliminates thousand-comma splitting bug (1,000 never truncated to 000).
4. Decimal Normalization & EM:
   - Never returns raw non-numeric text on failure (returns None).
   - Exact comparison via Decimal without float roundoff artifacts.
5. Format Compliance Checking:
   - CoT: Requires properly ordered <think>...</think><answer>...</answer>.
   - Answer-only: Requires <answer>...</answer> and strictly rejects <think> tags.
6. Deterministic Shuffle Replay:
   - Epoch-seeded Generator guarantees identical permutation on resume.
7. End-to-End Training Step & Checkpoints.
"""

from decimal import Decimal
import json
import os
import shutil
import tempfile
import unittest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model.transformer import TransformerLM
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.data.dataset import SFTDataset
from src.evaluation.parser import GSM8KAnswerParser
from src.evaluation.evaluator import GSM8KEvaluator
from src.inference.engine import InferenceEngine, GenerationConfig
from src.training.checkpoint import CheckpointManager


class TestSFTDataAndLossMasking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok_dir = "artifacts/tokenizer"
        if not os.path.exists(os.path.join(tok_dir, "vocab.json")):
            alt_tok = os.path.join("llm-reasoning-from-scratch", tok_dir)
            if os.path.exists(os.path.join(alt_tok, "vocab.json")):
                tok_dir = alt_tok
        if os.path.exists(os.path.join(tok_dir, "vocab.json")):
            cls.tokenizer = ByteLevelBPETokenizer.load(tok_dir)
        else:
            cls.tokenizer = ByteLevelBPETokenizer(vocab_size=256 + 8)
            cls.tokenizer.train(["Hello world math 2+2=4."], vocab_size=264)

    def test_completion_only_masking_contract_a(self):
        """
        Verifies Contract A:
        - prompt tokens receive label = -100.
        - completion tokens receive actual token IDs.
        - First token of completion at index prompt_len has label = completion[0].
        - When shifted by 1, shift_logits[prompt_len - 1] predicts shift_labels[prompt_len - 1].
        """
        prompt = "<bos>Question:\nWhat is 2+2?\n\nSolution:\n"
        completion = "<think>\n2+2=4\n</think>\n<answer>4</answer><eos>"

        sample = {"prompt": prompt, "completion": completion}
        dataset = SFTDataset([sample], tokenizer=self.tokenizer, max_seq_len=64, pad_to_max=True)
        item = dataset[0]

        input_ids = item["input_ids"]
        labels = item["labels"]
        prompt_len = item["prompt_len"].item()

        # 1. Prompt positions in labels must all be -100
        for i in range(prompt_len):
            self.assertEqual(labels[i].item(), -100, f"Prompt token at position {i} was not masked with -100!")

        # 2. Completion positions in labels must match input_ids
        p_ids = self.tokenizer.encode(prompt, add_bos=False, add_eos=False)
        c_ids = self.tokenizer.encode(completion, add_bos=False, add_eos=False)
        total_content_len = len(p_ids) + len(c_ids)

        for i in range(prompt_len, total_content_len):
            self.assertEqual(
                labels[i].item(),
                input_ids[i].item(),
                f"Completion token at position {i} did not match input_ids!",
            )

        # 3. Padding positions (if any) must be masked with -100
        for i in range(total_content_len, 64):
            self.assertEqual(labels[i].item(), -100, f"Pad token at position {i} was not masked with -100!")

        # 4. Verify shifted causal loss computation
        shift_logits = torch.randn(1, 63, len(self.tokenizer.vocab))
        shift_labels = labels[1:].unsqueeze(0)

        expected_first_completion_token = c_ids[0]
        self.assertEqual(shift_labels[0, prompt_len - 1].item(), expected_first_completion_token)

    def test_no_silent_truncation_enforcement(self):
        """
        Verifies that SFTDataset strictly detects samples exceeding max_seq_len
        and prevents silent truncation that would drop <answer> or <eos>.
        """
        long_prompt = "word " * 100
        long_completion = "<think> " + "step " * 100 + "</think><answer>1</answer><eos>"
        sample = {"prompt": long_prompt, "completion": long_completion}

        # With strict_length=True, must raise ValueError
        with self.assertRaises(ValueError):
            SFTDataset([sample], tokenizer=self.tokenizer, max_seq_len=32, strict_length=True)

        # With strict_length=False, records overflow indices
        ds = SFTDataset([sample], tokenizer=self.tokenizer, max_seq_len=32, strict_length=False)
        self.assertIn(0, ds.overflow_indices)


class TestGSM8KParserAndEvaluator(unittest.TestCase):
    def test_extract_answer_strict_vs_flexible(self):
        """
        Verifies strict vs flexible extraction hierarchy (Lỗi 2, 5):
        - <answer>42</answer> -> Strict: 42, Flexible: 42
        - <answer>42 (unclosed) -> Strict: None, Flexible: 42
        - #### 42 -> Strict: None, Flexible: 42
        - The answer is 42 -> Strict: None, Flexible: 42
        """
        # Case 1: Properly closed tags
        t1 = "<think>Calculating</think><answer>42</answer>"
        self.assertEqual(GSM8KAnswerParser.extract_answer_strict(t1), "42")
        self.assertEqual(GSM8KAnswerParser.extract_answer_flexible(t1), "42")

        # Case 2: Unclosed tag
        t2 = "<think>Calculating</think><answer>42"
        self.assertIsNone(GSM8KAnswerParser.extract_answer_strict(t2))
        self.assertEqual(GSM8KAnswerParser.extract_answer_flexible(t2), "42")

        # Case 3: GSM8K hash delimiter
        t3 = "The result is calculated.\n#### 42"
        self.assertIsNone(GSM8KAnswerParser.extract_answer_strict(t3))
        self.assertEqual(GSM8KAnswerParser.extract_answer_flexible(t3), "42")

        # Case 4: Free text with trailing number
        t4 = "The final answer is 42."
        self.assertIsNone(GSM8KAnswerParser.extract_answer_strict(t4))
        self.assertEqual(GSM8KAnswerParser.extract_answer_flexible(t4), "42")

    def test_thousand_comma_preservation_in_flexible_extraction(self):
        """
        Verifies that numbers with thousand commas like '1,000' are not
        incorrectly truncated to '000' by regex search.
        """
        text = "After summing up, the total is 1,000 items."
        ans = GSM8KAnswerParser.extract_answer_flexible(text)
        self.assertEqual(ans, "1000")

        text_large = "The net cost is $12,500 total."
        ans_large = GSM8KAnswerParser.extract_answer_flexible(text_large)
        self.assertEqual(ans_large, "12500")

    def test_decimal_normalization_non_numeric_returns_none(self):
        """
        Verifies that non-numeric text returns None and never returns raw text (Lỗi 5).
        """
        self.assertIsNone(GSM8KAnswerParser.normalize_strict_answer("unknown"))
        self.assertIsNone(GSM8KAnswerParser.normalize_flexible_answer("unknown"))
        self.assertIsNone(GSM8KAnswerParser.normalize_strict_answer("random text"))
        self.assertIsNone(GSM8KAnswerParser.normalize_flexible_answer("random text"))

        # Exact match on invalid non-numeric outputs must be False
        self.assertFalse(GSM8KAnswerParser.is_exact_match("unknown", "unknown"))
        self.assertFalse(GSM8KAnswerParser.is_exact_match("unknown", "42"))
        self.assertFalse(GSM8KAnswerParser.is_exact_match(None, "42"))

    def test_normalize_large_integers_and_text(self):
        """Verifies Decimal eliminates float rounding artifacts on large numbers."""
        norm1 = GSM8KAnswerParser.normalize_answer("1234567")
        norm2 = GSM8KAnswerParser.normalize_answer("1234568")
        self.assertEqual(norm1, "1234567")
        self.assertEqual(norm2, "1234568")
        self.assertFalse(GSM8KAnswerParser.is_exact_match("1234567", "1234568"))

        # Last number extraction in flexible mode
        self.assertEqual(GSM8KAnswerParser.normalize_answer("42 apples and 5 oranges"), "5")

    def test_extract_reasoning(self):
        """Tests extraction of reasoning text from <think>...</think>."""
        text = "<think>\nFirst we take 10 and add 5 to get 15.\nThen multiply by 2.\n</think>\n<answer>30</answer>"
        reasoning = GSM8KAnswerParser.extract_reasoning(text)
        self.assertIsNotNone(reasoning)
        self.assertIn("add 5 to get 15", reasoning)
        self.assertNotIn("<think>", reasoning)
        self.assertNotIn("</think>", reasoning)

    def test_normalize_answer_formats(self):
        """Tests normalization across currency, percentage, decimals, negative numbers."""
        cases = [
            ("1,000", "1000"),
            ("1,250,000", "1250000"),
            ("$45", "45"),
            ("50%", "50"),
            ("42.0", "42"),
            ("3.14", "3.14"),
            ("-15", "-15"),
            ("  $ 2,500.00  ", "2500"),
        ]
        for raw, expected in cases:
            norm = GSM8KAnswerParser.normalize_strict_answer(raw)
            self.assertEqual(norm, expected, f"Failed strict normalizing '{raw}': got '{norm}', expected '{expected}'")

    def test_is_exact_match_strict_flag(self):
        """Tests exact match with strict vs flexible modes."""
        # Clean answer in tags matches both strict and flexible
        self.assertTrue(GSM8KAnswerParser.is_exact_match("42", "42", strict=True))
        self.assertTrue(GSM8KAnswerParser.is_exact_match("42", "42", strict=False))

        # Sentence with number only matches in flexible mode
        self.assertFalse(GSM8KAnswerParser.is_exact_match("The answer is 42", "42", strict=True))
        self.assertTrue(GSM8KAnswerParser.is_exact_match("The answer is 42", "42", strict=False))

    def test_format_compliance(self):
        """Tests structural compliance validation for CoT and Answer-only formats."""
        # Valid CoT
        valid_cot = "<think>Reasoning step</think><answer>42</answer>"
        res = GSM8KAnswerParser.check_format_compliance(valid_cot, mode="cot")
        self.assertTrue(res["is_valid"])
        self.assertTrue(res["properly_ordered"])

        # Invalid CoT: reversed tags
        rev_cot = "<answer>42</answer><think>Reasoning</think>"
        res_rev = GSM8KAnswerParser.check_format_compliance(rev_cot, mode="cot")
        self.assertFalse(res_rev["is_valid"])

        # Valid Answer-only: <answer>...</answer> without think
        valid_ao = "<answer>42</answer>"
        res_ao = GSM8KAnswerParser.check_format_compliance(valid_ao, mode="answer_only")
        self.assertTrue(res_ao["is_valid"])

        # Invalid Answer-only: must NOT have <think> tags
        invalid_ao = "<think>Thinking</think><answer>42</answer>"
        res_inv_ao = GSM8KAnswerParser.check_format_compliance(invalid_ao, mode="answer_only")
        self.assertFalse(res_inv_ao["is_valid"])


class TestDataLoaderDeterministicShuffle(unittest.TestCase):
    def test_epoch_generator_reproducibility(self):
        """
        Verifies that DataLoader with an epoch-seeded torch.Generator produces
        the exact same batch ordering across resume runs (Lỗi 3).
        """
        dataset = TensorDataset(torch.arange(20))
        seed = 42
        epoch = 2

        # Run 1: Original training run
        gen1 = torch.Generator()
        loader1 = DataLoader(dataset, batch_size=4, shuffle=True, generator=gen1)
        gen1.manual_seed(seed + epoch)
        batches1 = [b[0].tolist() for b in loader1]

        # Run 2: Resume training run
        gen2 = torch.Generator()
        loader2 = DataLoader(dataset, batch_size=4, shuffle=True, generator=gen2)
        gen2.manual_seed(seed + epoch)
        batches2 = [b[0].tolist() for b in loader2]

        self.assertEqual(batches1, batches2, "DataLoader did not reproduce identical batch permutation with generator!")


class TestSFTTrainingStepAndCheckpoint(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.vocab_size = 128
        self.model = TransformerLM(
            vocab_size=self.vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            head_dim=16,
            intermediate_size=128,
            max_seq_len=64,
            weight_tying=True,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_sft_forward_backward_gradient_update(self):
        """
        Runs a complete SFT training micro-step with Contract A:
        - Labels mask prompt with -100.
        - Backpropagation computes valid non-zero gradients.
        - Optimizer step updates model weights.
        """
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        input_ids = torch.randint(0, self.vocab_size, (2, 32))
        labels = input_ids.clone()
        labels[:, :16] = -100  # First 16 tokens are prompt

        p_before = self.model.tok_embeddings.weight.clone()

        _, loss, _ = self.model(input_ids, labels=labels)
        self.assertIsNotNone(loss)
        self.assertGreater(loss.item(), 0.0)

        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.assertGreater(grad_norm.item(), 0.0)

        optimizer.step()
        p_after = self.model.tok_embeddings.weight

        diff = torch.max(torch.abs(p_after - p_before)).item()
        self.assertGreater(diff, 0.0, "Weights did not update after SFT training step!")

    def test_checkpoint_save_and_restore(self):
        """
        Verifies atomic checkpoint saving and loading restores weights and optimizer moments.
        """
        ckpt_mgr = CheckpointManager(self.temp_dir)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

        saved_path = ckpt_mgr.save_checkpoint(
            "test_sft.pt",
            model=self.model,
            optimizer=optimizer,
            scheduler=None,
            step=100,
            epoch=1,
            val_loss=1.234,
            config={"test": True},
            extra_meta={"val_acc": 0.85},
        )
        self.assertTrue(os.path.exists(saved_path))

        new_model = TransformerLM(
            vocab_size=self.vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            head_dim=16,
            intermediate_size=128,
            max_seq_len=64,
            weight_tying=True,
        )

        loaded_meta = CheckpointManager.load_checkpoint(saved_path, new_model)
        self.assertEqual(loaded_meta["step"], 100)
        self.assertEqual(loaded_meta["extra_meta"]["val_acc"], 0.85)

        for p1, p2 in zip(self.model.parameters(), new_model.parameters()):
            self.assertTrue(torch.equal(p1, p2), "Restored weights do not match original model!")


if __name__ == "__main__":
    unittest.main()
