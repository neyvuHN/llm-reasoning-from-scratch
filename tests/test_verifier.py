"""
Unit tests for safe arithmetic evaluation, verifiers, and rerankers.
Validates zero data leakage, safe AST parsing, complexity bounds, and invalid candidate filtering.
"""

from __future__ import annotations

import unittest
from src.evaluation.verifier import (
    safe_eval_arithmetic_expr,
    CandidateTrace,
    FormatVerifier,
    ArithmeticVerifier,
    ConsistencyVerifier,
    CombinedVerifier,
)


class TestSafeArithmeticEvaluation(unittest.TestCase):
    def test_basic_operations(self):
        self.assertAlmostEqual(safe_eval_arithmetic_expr("2 + 3"), 5.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("10 - 4"), 6.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("6 * 7"), 42.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("15 / 3"), 5.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("2 ** 3"), 8.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("17 // 3"), 5.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("17 % 5"), 2.0)

    def test_precedence_and_parentheses(self):
        self.assertAlmostEqual(safe_eval_arithmetic_expr("2 + 3 * 4"), 14.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("(2 + 3) * 4"), 20.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("100 / (4 * 5)"), 5.0)

    def test_decimals_and_commas(self):
        self.assertAlmostEqual(safe_eval_arithmetic_expr("1,000 * 2"), 2000.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("2.5 + 3.75"), 6.25)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("- 15 + 5"), -10.0)

    def test_unicode_symbols(self):
        self.assertAlmostEqual(safe_eval_arithmetic_expr("2 × 12"), 24.0)
        self.assertAlmostEqual(safe_eval_arithmetic_expr("100 ÷ 4"), 25.0)

    def test_zero_division_safety(self):
        self.assertIsNone(safe_eval_arithmetic_expr("10 / 0"))
        self.assertIsNone(safe_eval_arithmetic_expr("10 // 0"))
        self.assertIsNone(safe_eval_arithmetic_expr("10 % 0"))

    def test_injection_prevention(self):
        self.assertIsNone(safe_eval_arithmetic_expr("__import__('os').system('echo 1')"))
        self.assertIsNone(safe_eval_arithmetic_expr("open('/etc/passwd')"))
        self.assertIsNone(safe_eval_arithmetic_expr("eval('2+2')"))
        self.assertIsNone(safe_eval_arithmetic_expr("print(123)"))
        self.assertIsNone(safe_eval_arithmetic_expr("a + b"))
        self.assertIsNone(safe_eval_arithmetic_expr("lambda x: x"))

    def test_complexity_limits(self):
        # 1. Depth limit: nested parentheses > 10 levels
        deep_expr = "(" * 15 + "1" + " + 1)" * 15
        self.assertIsNone(safe_eval_arithmetic_expr(deep_expr))

        # 2. Node count limit: > 50 operators / numbers
        long_expr = " + ".join(["1"] * 60)
        self.assertIsNone(safe_eval_arithmetic_expr(long_expr))

        # 3. Exponent bound
        self.assertIsNone(safe_eval_arithmetic_expr("2 ** 100"))


class TestVerifiers(unittest.TestCase):
    def setUp(self):
        self.good_trace = CandidateTrace.from_raw_generation(
            0,
            "<think>\nNatalia has 20 clips and buys 8 more.\n20 + 8 = <<20+8=28>> 28\n</think>\n<answer>28</answer>",
        )
        self.bad_arith_trace = CandidateTrace.from_raw_generation(
            1,
            "<think>\nNatalia has 20 clips and buys 8 more.\n20 + 8 = <<20+8=35>> 35\n</think>\n<answer>35</answer>",
        )
        self.bad_format_trace = CandidateTrace.from_raw_generation(
            2,
            "Natalia buys 8 clips so 20 + 8 = 28. The answer is 28.",
        )
        self.invalid_trace = CandidateTrace.from_raw_generation(
            3,
            "<think>No answer or numbers here at all</think>",
        )

    def test_format_verifier(self):
        verifier = FormatVerifier()
        pool = [self.good_trace, self.bad_format_trace, self.invalid_trace]

        s_good = verifier.score_candidate(self.good_trace, pool)
        s_bad_fmt = verifier.score_candidate(self.bad_format_trace, pool)
        s_invalid = verifier.score_candidate(self.invalid_trace, pool)

        self.assertGreater(s_good, s_bad_fmt)
        self.assertGreater(s_bad_fmt, s_invalid)

    def test_arithmetic_verifier(self):
        verifier = ArithmeticVerifier()
        pool = [self.good_trace, self.bad_arith_trace]

        s_good = verifier.score_candidate(self.good_trace, pool)
        s_bad = verifier.score_candidate(self.bad_arith_trace, pool)

        self.assertGreater(s_good, s_bad)
        self.assertAlmostEqual(s_good, 1.0, places=2)
        self.assertLess(s_bad, 0.4)

    def test_equation_extraction_robustness(self):
        verifier = ArithmeticVerifier()

        # 1. Standard text equation
        eq1 = verifier.extract_equations("2 + 3 = 5")
        self.assertEqual(eq1, [("2 + 3", "5")])

        # 2. Unicode multiplication
        eq2 = verifier.extract_equations("2 × 3 = 6")
        self.assertEqual(eq2, [("2 × 3", "6")])

        # 3. Thousand separator commas
        eq3 = verifier.extract_equations("1,000 + 2 = 1002")
        self.assertEqual(eq3, [("1,000 + 2", "1002")])

        # 4. Negative operand at start
        eq4 = verifier.extract_equations("-2 + 3 = 1")
        self.assertEqual(eq4, [("-2 + 3", "1")])

        # 5. Parentheses at start
        eq5 = verifier.extract_equations("(2 + 3) * 4 = 20")
        self.assertEqual(eq5, [("(2 + 3) * 4", "20")])

        # 6. Exponentiation
        eq6 = verifier.extract_equations("2^3 = 8")
        self.assertEqual(eq6, [("2^3", "8")])

        # 7. Multi-line without crossing newlines
        eq7 = verifier.extract_equations("2 + 3 = 5\n6 + 4 = 10")
        self.assertEqual(eq7, [("2 + 3", "5"), ("6 + 4", "10")])

        # 8. Deduplication with annotation
        eq8 = verifier.extract_equations("Frankie has 6+2+2 = <<6+2+2=10>>10 pets.")
        self.assertEqual(eq8, [("6+2+2", "10")])

    def test_consistency_verifier(self):
        verifier = ConsistencyVerifier()
        pool = [self.good_trace, self.bad_arith_trace, self.bad_format_trace]

        s_c0 = verifier.score_candidate(self.good_trace, pool)
        s_c1 = verifier.score_candidate(self.bad_arith_trace, pool)

        self.assertAlmostEqual(s_c0, 2.0 / 3.0)
        self.assertAlmostEqual(s_c1, 1.0 / 3.0)

    def test_combined_verifier_and_reranking(self):
        verifier = CombinedVerifier(w_format=0.3, w_arith=0.4, w_consist=0.3)
        pool = [self.bad_arith_trace, self.good_trace, self.invalid_trace]

        best_cand, ranked = verifier.rerank(pool)
        self.assertIsNotNone(best_cand)
        self.assertEqual(best_cand.candidate_id, 0)
        self.assertEqual(best_cand.normalized_answer, "28")

    def test_invalid_candidate_never_wins(self):
        # Candidate 0 has valid math <<10+10=20>> but is explicitly invalid (no final answer)
        # Candidate 1 has imperfect format but VALID answer 28
        inv_cand = CandidateTrace(
            candidate_id=0,
            raw_text="<think>10 + 10 = <<10+10=20>> 20</think>",
            is_valid_answer=False,
            normalized_answer=None,
        )
        val_cand = CandidateTrace.from_raw_generation(
            1, "Natalia has 28 clips"  # Extractable flexible answer: 28
        )

        verifier = ArithmeticVerifier()
        best, ranked = verifier.rerank([inv_cand, val_cand])

        # Must select the VALID candidate, even if invalid candidate has correct step math
        self.assertIsNotNone(best)
        self.assertEqual(best.candidate_id, 1)
        self.assertEqual(best.normalized_answer, "28")
        # Ranked list must not contain invalid candidate
        self.assertEqual(len(ranked), 1)

    def test_all_invalid_returns_none(self):
        inv1 = CandidateTrace.from_raw_generation(0, "<think>nothing</think>")
        inv2 = CandidateTrace.from_raw_generation(1, "hello world")
        verifier = FormatVerifier()
        best, ranked = verifier.rerank([inv1, inv2])
        self.assertIsNone(best)
        self.assertEqual(ranked, [])

    def test_combined_verifier_rejects_negative_weights(self):
        with self.assertRaises(ValueError):
            CombinedVerifier(w_format=-0.1, w_arith=0.5, w_consist=0.5)
        with self.assertRaises(ValueError):
            CombinedVerifier(w_format=0.0, w_arith=0.0, w_consist=0.0)

    def test_deterministic_tie_breaking(self):
        verifier = FormatVerifier()
        t1 = CandidateTrace.from_raw_generation(10, "<think>Step</think><answer>42</answer>")
        t2 = CandidateTrace.from_raw_generation(20, "<think>Step</think><answer>42</answer>")

        best, _ = verifier.rerank([t1, t2])
        self.assertEqual(best.candidate_id, 10)

        best_swapped, _ = verifier.rerank([t2, t1])
        self.assertEqual(best_swapped.candidate_id, 20)


if __name__ == "__main__":
    unittest.main()
