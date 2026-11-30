"""
Unit tests for Test-Time Scaling (Greedy, Majority Voting, Best-of-N, Pass@k).
Validates baseline contract, tie-breaking rules, strict vs flexible voting, and metric computations.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import MagicMock

from src.evaluation.parser import GSM8KAnswerParser
from src.evaluation.verifier import (
    CandidateTrace,
    FormatVerifier,
    ArithmeticVerifier,
    CombinedVerifier,
)
from src.evaluation.test_time_scaling import (
    SampleCandidatePool,
    TestTimeScalingEvaluator,
    TestTimeScalingResult,
)


class TestSampleCandidatePool(unittest.TestCase):
    def setUp(self):
        self.question = "Janet has 3 cats. She gets 2 more. How many total?"
        self.ground_truth = "5"

        # Candidate 0: Wrong answer (6)
        self.c0 = CandidateTrace.from_raw_generation(
            0, "<think>3 + 2 = <<3+2=6>> 6</think><answer>6</answer>"
        )
        # Candidate 1: Correct answer (5)
        self.c1 = CandidateTrace.from_raw_generation(
            1, "<think>3 + 2 = <<3+2=5>> 5</think><answer>5</answer>"
        )
        # Candidate 2: Correct answer (5)
        self.c2 = CandidateTrace.from_raw_generation(
            2, "<think>3 + 2 = <<3+2=5>> 5</think><answer>5</answer>"
        )
        # Candidate 3: Wrong answer (6)
        self.c3 = CandidateTrace.from_raw_generation(
            3, "<think>3 + 2 = <<3+2=6>> 6</think><answer>6</answer>"
        )
        # Candidate 4: Unparsable / invalid
        self.c4 = CandidateTrace.from_raw_generation(
            4, "<think>Cats are cute and jump around</think>"
        )

        self.pool = SampleCandidatePool(
            sample_id=1,
            question=self.question,
            ground_truth=self.ground_truth,
            greedy_candidate=self.c0,
            candidates=[self.c0, self.c1, self.c2, self.c3, self.c4],
        )

    def test_pass_at_k(self):
        # K=1 only has c0 (wrong) -> False
        self.assertFalse(self.pool.pass_at_k(1, strict=False))
        # K=3 includes c1 and c2 (correct) -> True
        self.assertTrue(self.pool.pass_at_k(3, strict=False))
        # K=5 includes correct -> True
        self.assertTrue(self.pool.pass_at_k(5, strict=False))

    def test_majority_voting_k1(self):
        res1 = self.pool.majority_vote(1, strict=False)
        self.assertEqual(res1.selected_answer, "6")
        self.assertFalse(res1.is_correct)
        self.assertEqual(res1.total_candidates, 1)

    def test_majority_voting_k3(self):
        # Candidates in K=3: [c0(ans=6), c1(ans=5), c2(ans=5)]
        # Vote counts: {6: 1, 5: 2} -> Winner is 5!
        res3 = self.pool.majority_vote(3, strict=False)
        self.assertEqual(res3.selected_answer, "5")
        self.assertTrue(res3.is_correct)
        self.assertEqual(res3.vote_counts["5"], 2)
        self.assertEqual(res3.vote_counts["6"], 1)

    def test_majority_voting_pure_baseline_tie_breaker(self):
        # Candidates in K=4: [c0(ans=6), c1(ans=5), c2(ans=5), c3(ans=6)]
        # Vote counts: {6: 2, 5: 2} -> 2-way TIE!
        # §1.4.6 requirement: Pure baseline tie-breaker is first-seen candidate in the fixed pool order.
        # c0 appears first at index 0 with answer "6", so "6" MUST win the tie!
        res4 = self.pool.majority_vote(4, strict=False)
        self.assertTrue(res4.is_tie)
        self.assertEqual(res4.selected_answer, "6")
        self.assertEqual(res4.selected_candidate_idx, 0)

    def test_majority_voting_strict_vs_flexible(self):
        # Candidate 0: Valid format with <answer>5</answer>
        # Candidate 1: Flexible only (e.g. "Answer: 6") - NO <answer> tag
        # Candidate 2: Flexible only (e.g. "Answer: 6") - NO <answer> tag
        c_strict = CandidateTrace.from_raw_generation(0, "<think>Ok</think><answer>5</answer>")
        c_flex1 = CandidateTrace.from_raw_generation(1, "Natalia has 6 clips left.")
        c_flex2 = CandidateTrace.from_raw_generation(2, "Natalia has 6 clips left.")

        pool = SampleCandidatePool(
            sample_id=10,
            question="test",
            ground_truth="5",
            candidates=[c_strict, c_flex1, c_flex2],
        )

        # Under strict=True: only c_strict has valid <answer> tag to vote!
        # Winner is "5"!
        res_strict = pool.majority_vote(3, strict=True)
        self.assertEqual(res_strict.selected_answer, "5")
        self.assertTrue(res_strict.is_correct)
        self.assertEqual(res_strict.total_valid_votes, 1)

        # Under strict=False: all candidates can vote.
        # "6" gets 2 votes, "5" gets 1 vote. Winner is "6"!
        res_flex = pool.majority_vote(3, strict=False)
        self.assertEqual(res_flex.selected_answer, "6")
        self.assertFalse(res_flex.is_correct)
        self.assertEqual(res_flex.total_valid_votes, 3)

    def test_majority_voting_with_invalid_candidates(self):
        # Pool with 2 invalid traces and 1 valid trace
        inv1 = CandidateTrace.from_raw_generation(0, "No tags or answer")
        inv2 = CandidateTrace.from_raw_generation(1, "Still no answer")
        val = CandidateTrace.from_raw_generation(2, "<think>Ok</think><answer>5</answer>")

        pool = SampleCandidatePool(
            sample_id=2,
            question="test",
            ground_truth="5",
            candidates=[inv1, inv2, val],
        )

        res = pool.majority_vote(3, strict=False)
        self.assertEqual(res.selected_answer, "5")
        self.assertTrue(res.is_correct)
        self.assertEqual(res.total_valid_votes, 1)
        self.assertEqual(res.total_candidates, 3)

    def test_majority_voting_all_invalid(self):
        inv1 = CandidateTrace.from_raw_generation(0, "No tags")
        inv2 = CandidateTrace.from_raw_generation(1, "No tags")
        pool = SampleCandidatePool(
            sample_id=3,
            question="test",
            ground_truth="5",
            candidates=[inv1, inv2],
        )
        res = pool.majority_vote(2, strict=False)
        self.assertIsNone(res.selected_answer)
        self.assertFalse(res.is_correct)

    def test_best_of_n_arithmetic(self):
        arith_ver = ArithmeticVerifier()
        bon = self.pool.best_of_n(2, arith_ver, strict=False)
        self.assertEqual(bon.selected_answer, "5")
        self.assertTrue(bon.is_correct)
        self.assertEqual(bon.selected_candidate_idx, 1)


class TestTestTimeScalingMetrics(unittest.TestCase):
    def test_export_and_summarize(self):
        # Create 2 mock pools
        p1 = SampleCandidatePool(
            sample_id=0,
            question="q1",
            ground_truth="10",
            greedy_candidate=CandidateTrace.from_raw_generation(0, "<answer>10</answer>"),
            candidates=[
                CandidateTrace.from_raw_generation(0, "<think><<5+5=10>></think><answer>10</answer>", generated_tokens=20, latency_s=0.1),
                CandidateTrace.from_raw_generation(1, "<think><<5+5=10>></think><answer>10</answer>", generated_tokens=20, latency_s=0.1),
                CandidateTrace.from_raw_generation(2, "<think><<5+5=12>></think><answer>12</answer>", generated_tokens=20, latency_s=0.1),
            ],
        )
        p2 = SampleCandidatePool(
            sample_id=1,
            question="q2",
            ground_truth="20",
            greedy_candidate=CandidateTrace.from_raw_generation(0, "<answer>99</answer>"),
            candidates=[
                CandidateTrace.from_raw_generation(0, "<think><<10+10=99>></think><answer>99</answer>", generated_tokens=25, latency_s=0.12),
                CandidateTrace.from_raw_generation(1, "<think><<10+10=20>></think><answer>20</answer>", generated_tokens=25, latency_s=0.12),
                CandidateTrace.from_raw_generation(2, "<think><<10+10=20>></think><answer>20</answer>", generated_tokens=25, latency_s=0.12),
            ],
        )

        evaluator = TestTimeScalingEvaluator(
            engine=MagicMock(),
            tokenizer=MagicMock(),
            k_values=[1, 3],
        )

        result = evaluator.compute_metrics_from_pools([p1, p2])

        # Verify greedy accuracy: p1 is right (10), p2 is wrong (99) -> 50%
        self.assertAlmostEqual(result.greedy_strict_acc, 0.5)

        # Verify Pass@k:
        # At k=1: p1 has 10 (right), p2 has 99 (wrong) -> 50%
        # At k=3: p1 has 10 (right), p2 has 20 (right) -> 100%
        self.assertAlmostEqual(result.pass_at_k[1], 0.5)
        self.assertAlmostEqual(result.pass_at_k[3], 1.0)

        # Verify Majority Voting:
        self.assertAlmostEqual(result.voting_flexible_acc[1], 0.5)
        self.assertAlmostEqual(result.voting_flexible_acc[3], 1.0)

        # Check export CSV and JSONL with detailed decisions
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = f"{tmpdir}/metrics.csv"
            jsonl_path = f"{tmpdir}/candidates.jsonl"
            result.export_csv(csv_path)
            result.export_jsonl(jsonl_path)

            import os
            self.assertTrue(os.path.exists(csv_path))
            self.assertTrue(os.path.exists(jsonl_path))

            with open(csv_path, "r", encoding="utf-8") as f:
                csv_lines = f.readlines()
            self.assertIn("match_mode", csv_lines[0])
            self.assertIn("observed_pass_at_k", csv_lines[0])

            # Inspect JSONL contents to verify granular decisions are saved
            with open(jsonl_path, "r", encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
            self.assertEqual(len(lines), 2)
            self.assertIn("decisions", lines[0])
            self.assertIn("majority_voting", lines[0]["decisions"])
            self.assertIn("best_of_n", lines[0]["decisions"])
            self.assertIn("observed_pass_at_k", lines[0]["decisions"])

    def test_evaluate_dual_temperatures(self):
        engine = MagicMock()
        engine.device.type = "cpu"

        # Mock generation response
        def mock_generate(prompt, config):
            res = MagicMock()
            res.generated_text = "<think>2+2=<<2+2=4>>4</think><answer>4</answer>"
            res.generated_ids = [1, 2, 3]
            return res

        engine.generate.side_effect = mock_generate

        tokenizer = MagicMock()
        tokenizer.special_tokens = {"</answer>": 100, "<eos>": 101}
        tokenizer.encode.return_value = [1, 2]

        evaluator = TestTimeScalingEvaluator(
            engine=engine,
            tokenizer=tokenizer,
            k_values=[1, 3],
            candidate_seeds=[42, 43, 44],
        )

        samples = [
            {"question": "What is 2+2?", "final_answer": "4"},
            {"question": "What is 3+1?", "final_answer": "4"},
        ]

        res_t04, res_t08 = evaluator.evaluate_dual_temperatures(
            samples=samples,
            temperatures=(0.4, 0.8),
            verbose=False,
        )

        self.assertEqual(res_t04.total_samples, 2)
        self.assertEqual(res_t08.total_samples, 2)
        self.assertAlmostEqual(res_t04.greedy_flexible_acc, 1.0)
        self.assertAlmostEqual(res_t08.greedy_flexible_acc, 1.0)
        self.assertAlmostEqual(res_t04.voting_flexible_acc[3], 1.0)
        self.assertAlmostEqual(res_t08.voting_flexible_acc[3], 1.0)


if __name__ == "__main__":
    unittest.main()
