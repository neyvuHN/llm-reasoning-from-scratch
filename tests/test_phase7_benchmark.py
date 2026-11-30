"""
Unit and Integration Tests for Phase 7 Benchmark Engine and Analysis Pipeline.
Verifies:
- Bootstrap confidence interval calculation.
- Point-Biserial and Spearman correlation calculation.
- End-to-end execution of eval_phase7_benchmark in mock mode.
- End-to-end execution of analyze_phase7_results.
- Deliverables structure and integrity.
"""

import json
import os
import shutil
import tempfile
import unittest

from src.evaluation.eval_phase7_benchmark import (
    compute_bootstrap_ci,
    run_phase7_benchmark,
)
from scripts.analyze_phase7_results import (
    safe_correlation,
    analyze_phase7,
)


class TestPhase7Benchmark(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="phase7_test_")

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_bootstrap_ci_computation(self):
        # 100% correct
        mean_1, lo_1, hi_1 = compute_bootstrap_ci([1] * 100)
        self.assertAlmostEqual(mean_1, 100.0, places=1)
        self.assertAlmostEqual(lo_1, 100.0, places=1)
        self.assertAlmostEqual(hi_1, 100.0, places=1)

        # 50% correct
        flags = [1] * 50 + [0] * 50
        mean_50, lo_50, hi_50 = compute_bootstrap_ci(flags)
        self.assertAlmostEqual(mean_50, 50.0, places=1)
        self.assertTrue(lo_50 < 50.0 < hi_50)

    def test_safe_correlation(self):
        x = [10.0, 20.0, 30.0, 40.0, 50.0]
        y = [1.0, 2.0, 3.0, 4.0, 5.0]
        p_r, s_r = safe_correlation(x, y)
        self.assertAlmostEqual(p_r, 1.0, places=2)
        self.assertAlmostEqual(s_r, 1.0, places=2)

        # Flat values edge case
        p_flat, s_flat = safe_correlation([5.0] * 5, [1.0] * 5)
        self.assertEqual(p_flat, 0.0)
        self.assertEqual(s_flat, 0.0)

    def test_phase7_end_to_end_pipeline(self):
        # 1. Run eval_phase7_benchmark in mock mode for 1 sample
        summary = run_phase7_benchmark(
            output_dir=self.test_dir,
            max_eval_samples=1,
            allow_mock_weights_for_testing=True,
            skip_13m=True,  # Test 90M execution
        )

        self.assertIn("model_90m", summary)
        self.assertIn("temperature_ablation_pass1", summary)
        self.assertIn("test_time_scaling_optimal_t04", summary)
        self.assertIn("test_time_scaling_baseline_t08", summary)

        raw_jsonl = os.path.join(self.test_dir, "gsm8k_test_raw_predictions.jsonl")
        summary_json = os.path.join(self.test_dir, "phase7_summary_metrics.json")
        self.assertTrue(os.path.exists(raw_jsonl))
        self.assertTrue(os.path.exists(summary_json))

        # 2. Run analyze_phase7 on the generated output
        analysis_res = analyze_phase7(
            raw_predictions_path=raw_jsonl,
            summary_metrics_path=summary_json,
            tokenizer_path="artifacts/tokenizer",
            output_dir=self.test_dir,
        )

        self.assertIn("short_under_60", analysis_res)
        self.assertIn("medium_60_to_120", analysis_res)
        self.assertIn("long_over_120", analysis_res)

        report_md = os.path.join(self.test_dir, "phase7_final_benchmark_report.md")
        length_csv = os.path.join(self.test_dir, "reasoning_length_analysis.csv")
        temp_csv = os.path.join(self.test_dir, "temperature_curve.csv")

        self.assertTrue(os.path.exists(report_md))
        self.assertTrue(os.path.exists(length_csv))
        self.assertTrue(os.path.exists(temp_csv))

        # Check content in report
        with open(report_md, "r", encoding="utf-8") as f:
            content = f.read()
            self.assertIn("MA TRẬN THỰC NGHIỆM CHÍNH THỨC", content)
            self.assertIn("ĐỘT PHÁ TEST-TIME SCALING", content)
            self.assertIn("BÓC TÁCH 5 CA LỖI ĐIỂN HÌNH", content)


if __name__ == "__main__":
    unittest.main()
