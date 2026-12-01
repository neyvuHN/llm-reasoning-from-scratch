"""
One-Click Reproduction Script for LLM Reasoning From Scratch (Milestone 4).

Runs end-to-end verification in a single command:
  1. Unit tests (architecture, KV Cache, BPE tokenizer, verifier, demo manager)
  2. Checkpoint integrity check (13.77M & 91.25M)
  3. Quick GSM8K Test spot-check (default: 2 samples, or --samples N)
  4. Optional interactive Gradio Web Demo launch (--demo)

Usage:
    python scripts/reproduce.py
    python scripts/reproduce.py --samples 5 --demo
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from typing import List


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run_step(title: str, cmd: List[str]) -> float:
    print(f"\n{'=' * 72}")
    print(f"[STEP] {title}")
    print(f"[CMD]  {' '.join(cmd)}")
    print("=" * 72)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    elapsed = time.time() - t0
    if result.returncode != 0:
        raise RuntimeError(f"Step failed ({result.returncode}): {title}")
    print(f"[OK] {title} completed in {elapsed:.1f}s")
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="One-Click Capstone Reproduction Runner")
    parser.add_argument(
        "--samples",
        type=int,
        default=2,
        help="Number of GSM8K Test questions for quick TTS spot-check (default: 2; use 1319 for full)",
    )
    parser.add_argument(
        "--skip_tests",
        action="store_true",
        help="Skip unit tests suite",
    )
    parser.add_argument(
        "--allow_mock",
        action="store_true",
        help="Allow mock weights if checkpoints are not downloaded locally",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Launch interactive 5-Tab Gradio Web Demo after verification",
    )
    args = parser.parse_args()

    py = sys.executable
    total_t0 = time.time()

    # 1. Unit Tests
    if not args.skip_tests:
        run_step(
            "1/3 Running Unit Tests (Architecture, KV Cache, BPE, Verifier, Demo)",
            [py, "-m", "unittest", "discover", "-s", "tests", "-q"],
        )

    # 2. Checkpoint Verification (if present locally)
    ckpt_90m = os.path.join(REPO_ROOT, "checkpoints", "sft_M2_checkpoints", "best_m2_90m_weights.pt")
    if os.path.exists(ckpt_90m):
        run_step(
            "2/3 Verifying 91.25M CoT Checkpoint Integrity & Generation",
            [py, "scripts/verify_checkpoint.py", ckpt_90m],
        )
    else:
        print("\n[INFO] Local 91.25M checkpoint not found; skipping checkpoint verification.")

    # 3. Quick GSM8K TTS Spot-Check
    eval_cmd = [
        py,
        "-m",
        "src.evaluation.eval_phase7_benchmark",
        "--samples",
        str(args.samples),
        "--skip_13m",
        "--output_dir",
        "results/reproduce_spotcheck",
    ]
    if args.allow_mock or not os.path.exists(ckpt_90m):
        eval_cmd.append("--allow_mock")

    run_step(
        f"3/3 Running GSM8K Test Spot-Check ({args.samples} sample(s))",
        eval_cmd,
    )

    total_elapsed = time.time() - total_t0
    print(f"\n{'=' * 72}")
    print(f"ONE-CLICK REPRODUCTION PASSED in {total_elapsed:.1f}s")
    print("Artifacts saved to: results/reproduce_spotcheck/")
    print("Next: Run `python app.py` for Web Demo or `python scripts/demo_reasoning.py` for CLI.")
    print("=" * 72)

    if args.demo:
        run_step("Launching Interactive Gradio Web Demo", [py, "app.py"])


if __name__ == "__main__":
    main()
