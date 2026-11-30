"""
Phase 7 Final Comprehensive Evaluation Engine for Direction C.
Runs 100% fair benchmark on GSM8K Test Set (1,319 questions):
1. Evaluates Baseline 13.77M (Greedy T=0) on the exact same test set.
2. Frees VRAM sequentially before loading 90M model.
3. Evaluates 90M Model across 5 temperatures (T in {0.0, 0.2, 0.4, 0.6, 0.8}):
   - Optimal Candidate Pool (K=5) at T=0.4 for peak reasoning (Voting, BoN).
   - Baseline Candidate Pool (K=5) at T=0.8 for direct controlled comparison.
   - Verifier Ablation (Format, Arithmetic, Consistency, Combined).
   - Bootstrap 95% Confidence Intervals for all primary metrics.
   - Incremental auto-save and seamless resumption support.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False

from ..model.transformer import TransformerLM
from ..tokenizer.bpe import ByteLevelBPETokenizer
from ..inference.engine import InferenceEngine, GenerationConfig
from ..training.sft import parse_simple_yaml
from .parser import GSM8KAnswerParser
from .verifier import (
    CandidateTrace,
    FormatVerifier,
    ArithmeticVerifier,
    ConsistencyVerifier,
    CombinedVerifier,
)


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    if _HAS_YAML:
        return yaml.safe_load(content)
    return parse_simple_yaml(content)


def compute_bootstrap_ci(
    correct_array: List[int],
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Computes mean percentage and (lower_ci, upper_ci) via bootstrap resampling."""
    if not correct_array:
        return 0.0, 0.0, 0.0
    arr = np.array(correct_array, dtype=np.float32)
    mean_val = float(np.mean(arr) * 100.0)
    rng = np.random.RandomState(seed)
    boot_means = []
    n = len(arr)
    for _ in range(n_bootstraps):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means.append(float(np.mean(sample) * 100.0))
    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100.0))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100.0))
    return mean_val, lower, upper


def extract_ground_truth(item: Dict[str, Any], parser: GSM8KAnswerParser) -> Optional[str]:
    """Robustly extracts ground truth answer across various GSM8K dataset schemas."""
    if "final_answer" in item and item["final_answer"] is not None:
        return parser.normalize_answer(str(item["final_answer"]))
    if "ground_truth_answer" in item and item["ground_truth_answer"] is not None:
        return parser.normalize_answer(str(item["ground_truth_answer"]))
    if "completion" in item and item["completion"]:
        return parser.extract_answer(item["completion"], strict=False)
    if "answer" in item and item["answer"]:
        return parser.extract_answer(item["answer"], strict=False)
    return None


def run_phase7_benchmark(
    config_13m_path: str = "configs/model.yaml",
    weights_13m_path: str = "checkpoints/sft_M2_checkpoints/sft_cot_m0_500k_best_weights.pt",
    config_90m_path: str = "configs/model_90m.yaml",
    weights_90m_path: str = "checkpoints/sft_90m_cot/best_m2_90m_weights.pt",
    test_file: str = "data/processed/gsm8k_test.jsonl",
    output_dir: str = "results/phase7",
    max_eval_samples: Optional[int] = 1319,
    sampling_seeds: Sequence[int] = (42, 43, 44, 45, 46),
    allow_mock_weights_for_testing: bool = False,
    skip_13m: bool = False,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting Phase 7 Benchmark Pipeline on {device} ===")

    # 1. Load Tokenizer & Parser
    config_90m = load_yaml_config(config_90m_path)
    tok_path = config_90m.get("tokenizer", {}).get("path", "artifacts/tokenizer")
    tokenizer = ByteLevelBPETokenizer.load(tok_path)
    parser = GSM8KAnswerParser()

    stop_token_ids = [
        tokenizer.vocab.get("</answer>"),
        tokenizer.vocab.get("<eos>"),
    ]
    stop_token_ids = [tid for tid in stop_token_ids if tid is not None]

    # 2. Load Evaluation Dataset
    samples: List[Dict[str, Any]] = []
    if os.path.exists(test_file):
        with open(test_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line.strip()))
    elif allow_mock_weights_for_testing:
        print(f"[Notice] Offline test mode: Generating mock evaluation samples.")
        num_mock = min(10, max_eval_samples or 10)
        for i in range(num_mock):
            samples.append({
                "source_index": i,
                "question": f"Janet sells {i + 5} duck eggs per day. She sells them for $2 each. How much money does she make in 1 day?",
                "final_answer": f"{(i + 5) * 2}",
                "reasoning": f"She sells {i + 5} eggs at $2 each.\n<<{(i + 5)}*2={(i + 5) * 2}>>",
            })
    else:
        raise FileNotFoundError(f"CRITICAL: Test dataset not found at: {test_file}")

    if max_eval_samples is not None:
        eval_subset = samples[:max_eval_samples]
    else:
        eval_subset = samples
    total_samples = len(eval_subset)
    print(f"Total test questions to evaluate: {total_samples}")

    eval_tokens = 8 if allow_mock_weights_for_testing else 256

    # =========================================================================
    # PHASE A: Baseline 13.77M Greedy Benchmark (Fair Apples-to-Apples)
    # =========================================================================
    baseline_13m_predictions: Dict[int, Dict[str, Any]] = {}
    if not skip_13m and (os.path.exists(weights_13m_path) or allow_mock_weights_for_testing):
        print("\n--- [Phase A] Evaluating 13.77M Baseline on GSM8K Test (Greedy T=0) ---")
        cfg_13m = load_yaml_config(config_13m_path)["model"]
        model_13m = TransformerLM(
            vocab_size=cfg_13m.get("vocab_size", 8192),
            d_model=cfg_13m.get("d_model", 384),
            n_layers=cfg_13m.get("n_layers", 6),
            n_heads=cfg_13m.get("n_heads", 6),
            head_dim=cfg_13m.get("head_dim", 64),
            intermediate_size=cfg_13m.get("intermediate_size", 1024),
            max_seq_len=cfg_13m.get("max_seq_len", 2304),
            norm_eps=float(cfg_13m.get("norm_eps", 1e-5)),
            dropout=0.0,
            rope_base=float(cfg_13m.get("rope", {}).get("base", 10000.0)),
            weight_tying=cfg_13m.get("weight_tying", True),
        ).to(device)

        if os.path.exists(weights_13m_path):
            print(f"Loading 13.77M Baseline weights from: {weights_13m_path}")
            ckpt_13m = torch.load(weights_13m_path, map_location="cpu")
            st_13m = ckpt_13m.get("model_state_dict", ckpt_13m)
            model_13m.load_state_dict(st_13m)
        else:
            print("[Notice] Using mock weights for 13.77M in test mode.")

        model_13m.eval()
        engine_13m = InferenceEngine(model=model_13m, tokenizer=tokenizer, device=device)

        c_13m_correct = 0
        t_start_13m = time.time()
        for idx, item in enumerate(eval_subset):
            q = item.get("question", "")
            gt = extract_ground_truth(item, parser)
            prompt = f"<bos>Question:\n{q}\n\nSolution:\n"

            res_13m = engine_13m.generate(
                prompt,
                config=GenerationConfig(
                    max_new_tokens=eval_tokens,
                    do_sample=False,
                    temperature=0.0,
                    top_p=1.0,
                    stop_token_ids=stop_token_ids,
                ),
            )
            full_text_13m = prompt + res_13m.text
            pred_13m = parser.extract_answer(full_text_13m, strict=False)
            is_corr_13m = parser.is_exact_match(pred_13m, gt, strict=False) if (pred_13m and gt) else False
            if is_corr_13m:
                c_13m_correct += 1

            baseline_13m_predictions[idx] = {
                "pred_answer": pred_13m,
                "is_correct": is_corr_13m,
                "raw_text": full_text_13m,
            }

            if (idx + 1) % 100 == 0 or (idx + 1) == total_samples:
                print(f"  [13.77M] {idx + 1}/{total_samples} | Greedy: {c_13m_correct / (idx + 1) * 100:.2f}%")

        elapsed_13m = time.time() - t_start_13m
        print(f"✅ 13.77M Baseline Completed in {elapsed_13m / 60.0:.2f} min! Accuracy: {c_13m_correct / total_samples * 100:.2f}%")

        # Free VRAM immediately (Execution Guard 1)
        del engine_13m
        del model_13m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        print("🧹 13.77M model cleared from VRAM successfully.")
    else:
        print("[Notice] Skipping 13.77M evaluation (or weights not found).")

    # =========================================================================
    # PHASE B: 90M Model Full Comprehensive Evaluation
    # =========================================================================
    print("\n--- [Phase B] Evaluating 90M Model on GSM8K Test ---")
    cfg_90m = config_90m["model"]
    model_90m = TransformerLM(
        vocab_size=cfg_90m.get("vocab_size", 8192),
        d_model=cfg_90m.get("d_model", 768),
        n_layers=cfg_90m.get("n_layers", 12),
        n_heads=cfg_90m.get("n_heads", 12),
        head_dim=cfg_90m.get("head_dim", 64),
        intermediate_size=cfg_90m.get("intermediate_size", 2048),
        max_seq_len=cfg_90m.get("max_seq_len", 2304),
        norm_eps=float(cfg_90m.get("norm_eps", 1e-6)),
        dropout=0.0,
        rope_base=float(cfg_90m.get("rope", {}).get("base", 10000.0)),
        weight_tying=cfg_90m.get("weight_tying", True),
    ).to(device)

    if os.path.exists(weights_90m_path):
        print(f"Loading 90M weights from: {weights_90m_path}")
        ckpt_90m = torch.load(weights_90m_path, map_location="cpu")
        st_90m = ckpt_90m.get("model_state_dict", ckpt_90m)
        model_90m.load_state_dict(st_90m)
    elif allow_mock_weights_for_testing:
        print("[Notice] Using mock weights for 90M in test mode.")
    else:
        raise FileNotFoundError(f"CRITICAL: 90M weights not found at: {weights_90m_path}")

    model_90m.eval()
    engine_90m = InferenceEngine(model=model_90m, tokenizer=tokenizer, device=device)

    # Verifiers for Best-of-N Ablation (E6)
    fmt_verifier = FormatVerifier()
    arith_verifier = ArithmeticVerifier()
    consist_verifier = ConsistencyVerifier()
    combined_verifier = CombinedVerifier(w_format=0.2, w_arith=0.4, w_consist=0.4)

    # Check for incremental checkpoint resumption
    incremental_file = os.path.join(output_dir, "raw_test_incremental.jsonl")
    completed_records: Dict[int, Dict[str, Any]] = {}
    if os.path.exists(incremental_file):
        print(f"Detecting existing incremental checkpoint: {incremental_file}")
        with open(incremental_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line.strip())
                    completed_records[r["sample_idx"]] = r
        print(f"Resuming from sample {len(completed_records)} / {total_samples}...")

    raw_records: List[Dict[str, Any]] = []
    t_start_90m = time.time()

    for idx, item in enumerate(eval_subset):
        if idx in completed_records:
            raw_records.append(completed_records[idx])
            continue

        q = item.get("question", "")
        gt = extract_ground_truth(item, parser)
        prompt = f"<bos>Question:\n{q}\n\nSolution:\n"

        # -------------------------------------------------------------
        # 1. Greedy Generation (T=0.0)
        # -------------------------------------------------------------
        t0_sample = time.time()
        greedy_res = engine_90m.generate(
            prompt,
            config=GenerationConfig(
                max_new_tokens=eval_tokens,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
                stop_token_ids=stop_token_ids,
            ),
        )
        greedy_full = prompt + greedy_res.text
        greedy_pred = parser.extract_answer(greedy_full, strict=False)
        greedy_correct = parser.is_exact_match(greedy_pred, gt, strict=False) if (greedy_pred and gt) else False
        greedy_reasoning = parser.extract_reasoning(greedy_full)
        greedy_cot_tokens = len(tokenizer.encode(greedy_reasoning)) if greedy_reasoning else 0
        fmt_comp = GSM8KAnswerParser.check_format_compliance(greedy_full, mode="cot")

        # -------------------------------------------------------------
        # 2. Temperature Curve Sampling: T=0.2 & T=0.6 (Single sample, seed 42)
        # -------------------------------------------------------------
        # T = 0.2
        res_t02 = engine_90m.generate(
            prompt,
            config=GenerationConfig(
                max_new_tokens=eval_tokens,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                seed=42,
                stop_token_ids=stop_token_ids,
            ),
        )
        ans_t02 = parser.extract_answer(prompt + res_t02.text, strict=False)
        corr_t02 = parser.is_exact_match(ans_t02, gt, strict=False) if (ans_t02 and gt) else False

        # T = 0.6
        res_t06 = engine_90m.generate(
            prompt,
            config=GenerationConfig(
                max_new_tokens=eval_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                seed=42,
                stop_token_ids=stop_token_ids,
            ),
        )
        ans_t06 = parser.extract_answer(prompt + res_t06.text, strict=False)
        corr_t06 = parser.is_exact_match(ans_t06, gt, strict=False) if (ans_t06 and gt) else False

        # -------------------------------------------------------------
        # 3. Optimal Candidate Pool (K=5 at T=0.4) — Primary Direction C
        # -------------------------------------------------------------
        cands_t04: List[CandidateTrace] = []
        for s_idx, seed in enumerate(sampling_seeds):
            c_res = engine_90m.generate(
                prompt,
                config=GenerationConfig(
                    max_new_tokens=eval_tokens,
                    do_sample=True,
                    temperature=0.4,
                    top_p=0.95,
                    seed=seed,
                    stop_token_ids=stop_token_ids,
                ),
            )
            c_text = prompt + c_res.text
            trace = CandidateTrace.from_raw_generation(
                candidate_id=s_idx,
                raw_text=c_text,
                prompt=prompt,
                seed=seed,
            )
            cands_t04.append(trace)

        # -------------------------------------------------------------
        # 4. Baseline Candidate Pool (K=5 at T=0.8) — Comparative Ablation
        # -------------------------------------------------------------
        cands_t08: List[CandidateTrace] = []
        for s_idx, seed in enumerate(sampling_seeds):
            c_res = engine_90m.generate(
                prompt,
                config=GenerationConfig(
                    max_new_tokens=eval_tokens,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    seed=seed,
                    stop_token_ids=stop_token_ids,
                ),
            )
            c_text = prompt + c_res.text
            trace = CandidateTrace.from_raw_generation(
                candidate_id=s_idx,
                raw_text=c_text,
                prompt=prompt,
                seed=seed,
            )
            cands_t08.append(trace)

        sample_latency = time.time() - t0_sample

        # Helper to compute majority vote with deterministic first-seen tie-breaking
        def _get_majority_vote(c_list: List[CandidateTrace]) -> Optional[str]:
            votes = [c.normalized_answer for c in c_list if c.normalized_answer is not None]
            if not votes:
                return None
            return Counter(votes).most_common(1)[0][0]

        # Helper to compute pass@k
        def _is_pass_k(c_list: List[CandidateTrace]) -> bool:
            if not gt:
                return False
            return any(c.normalized_answer and parser.is_exact_match(c.normalized_answer, gt, strict=False) for c in c_list)

        # Voting & BoN at T=0.4 (K=1, 3, 5)
        voted_t04_k1 = _get_majority_vote(cands_t04[:1])
        voted_t04_k3 = _get_majority_vote(cands_t04[:3])
        voted_t04_k5 = _get_majority_vote(cands_t04[:5])

        bon_comb_k5, _ = combined_verifier.rerank(cands_t04[:5])
        bon_comb_k3, _ = combined_verifier.rerank(cands_t04[:3])
        bon_comb_k1, _ = combined_verifier.rerank(cands_t04[:1])

        bon_fmt_k5, _ = fmt_verifier.rerank(cands_t04[:5])
        bon_arith_k5, _ = arith_verifier.rerank(cands_t04[:5])
        bon_consist_k5, _ = consist_verifier.rerank(cands_t04[:5])

        # Voting & BoN at T=0.8 (K=1, 3, 5)
        voted_t08_k1 = _get_majority_vote(cands_t08[:1])
        voted_t08_k3 = _get_majority_vote(cands_t08[:3])
        voted_t08_k5 = _get_majority_vote(cands_t08[:5])
        bon_comb_t08_k5, _ = combined_verifier.rerank(cands_t08[:5])

        # Baseline 13.77M info for this sample
        b13m = baseline_13m_predictions.get(idx, {})

        rec = {
            "sample_idx": idx,
            "question": q,
            "ground_truth": gt,
            "latency_seconds": round(sample_latency, 3),
            "baseline_13m": {
                "pred_answer": b13m.get("pred_answer"),
                "is_correct": b13m.get("is_correct", False),
            },
            "greedy_90m": {
                "pred_answer": greedy_pred,
                "is_correct": greedy_correct,
                "cot_tokens": greedy_cot_tokens,
                "format_compliance": fmt_comp,
                "raw_completion": greedy_res.text,
            },
            "temp_curve": {
                "t00_correct": greedy_correct,
                "t02_correct": corr_t02,
                "t04_pass1_correct": parser.is_exact_match(cands_t04[0].normalized_answer, gt, strict=False) if (cands_t04 and cands_t04[0].normalized_answer and gt) else False,
                "t06_correct": corr_t06,
                "t08_pass1_correct": parser.is_exact_match(cands_t08[0].normalized_answer, gt, strict=False) if (cands_t08 and cands_t08[0].normalized_answer and gt) else False,
            },
            "tts_t04": {
                "pass_at_1": parser.is_exact_match(cands_t04[0].normalized_answer, gt, strict=False) if (cands_t04 and cands_t04[0].normalized_answer and gt) else False,
                "pass_at_3": _is_pass_k(cands_t04[:3]),
                "pass_at_5": _is_pass_k(cands_t04[:5]),
                "voting_k1_correct": parser.is_exact_match(voted_t04_k1, gt, strict=False) if (voted_t04_k1 and gt) else False,
                "voting_k3_correct": parser.is_exact_match(voted_t04_k3, gt, strict=False) if (voted_t04_k3 and gt) else False,
                "voting_k5_correct": parser.is_exact_match(voted_t04_k5, gt, strict=False) if (voted_t04_k5 and gt) else False,
                "bon_combined_n1_correct": parser.is_exact_match(bon_comb_k1.normalized_answer, gt, strict=False) if (bon_comb_k1 and bon_comb_k1.normalized_answer and gt) else False,
                "bon_combined_n3_correct": parser.is_exact_match(bon_comb_k3.normalized_answer, gt, strict=False) if (bon_comb_k3 and bon_comb_k3.normalized_answer and gt) else False,
                "bon_combined_n5_correct": parser.is_exact_match(bon_comb_k5.normalized_answer, gt, strict=False) if (bon_comb_k5 and bon_comb_k5.normalized_answer and gt) else False,
                "bon_format_n5_correct": parser.is_exact_match(bon_fmt_k5.normalized_answer, gt, strict=False) if (bon_fmt_k5 and bon_fmt_k5.normalized_answer and gt) else False,
                "bon_arith_n5_correct": parser.is_exact_match(bon_arith_k5.normalized_answer, gt, strict=False) if (bon_arith_k5 and bon_arith_k5.normalized_answer and gt) else False,
                "bon_consist_n5_correct": parser.is_exact_match(bon_consist_k5.normalized_answer, gt, strict=False) if (bon_consist_k5 and bon_consist_k5.normalized_answer and gt) else False,
                "candidates": [
                    {
                        "candidate_id": c.candidate_id,
                        "seed": c.seed,
                        "normalized_answer": c.normalized_answer,
                        "is_correct": parser.is_exact_match(c.normalized_answer, gt, strict=False) if (c.normalized_answer and gt) else False,
                        "reasoning_tokens": c.reasoning_tokens,
                        "raw_completion": c.raw_text,
                    }
                    for c in cands_t04
                ],
            },
            "tts_t08": {
                "pass_at_1": parser.is_exact_match(cands_t08[0].normalized_answer, gt, strict=False) if (cands_t08 and cands_t08[0].normalized_answer and gt) else False,
                "pass_at_3": _is_pass_k(cands_t08[:3]),
                "pass_at_5": _is_pass_k(cands_t08[:5]),
                "voting_k1_correct": parser.is_exact_match(voted_t08_k1, gt, strict=False) if (voted_t08_k1 and gt) else False,
                "voting_k3_correct": parser.is_exact_match(voted_t08_k3, gt, strict=False) if (voted_t08_k3 and gt) else False,
                "voting_k5_correct": parser.is_exact_match(voted_t08_k5, gt, strict=False) if (voted_t08_k5 and gt) else False,
                "bon_combined_n5_correct": parser.is_exact_match(bon_comb_t08_k5.normalized_answer, gt, strict=False) if (bon_comb_t08_k5 and bon_comb_t08_k5.normalized_answer and gt) else False,
            },
        }
        raw_records.append(rec)

        # Incremental auto-save every 25 samples (Execution Guard)
        with open(incremental_file, "a", encoding="utf-8") as f_inc:
            f_inc.write(json.dumps(rec) + "\n")

        if (idx + 1) % 25 == 0 or (idx + 1) == total_samples:
            n_curr = idx + 1
            g_acc = sum(1 for r in raw_records if r["greedy_90m"]["is_correct"]) / n_curr * 100
            v04_acc = sum(1 for r in raw_records if r["tts_t04"]["voting_k5_correct"]) / n_curr * 100
            b04_acc = sum(1 for r in raw_records if r["tts_t04"]["bon_combined_n5_correct"]) / n_curr * 100
            v08_acc = sum(1 for r in raw_records if r["tts_t08"]["voting_k5_correct"]) / n_curr * 100
            print(
                f"[{n_curr}/{total_samples}] Greedy: {g_acc:.2f}% | "
                f"Vote@5(T=0.4): {v04_acc:.2f}% | BoN@5(T=0.4): {b04_acc:.2f}% | Vote@5(T=0.8): {v08_acc:.2f}%"
            )

    elapsed_90m = time.time() - t_start_90m
    print(f"\n✅ 90M Evaluation Finished in {elapsed_90m / 60.0:.2f} min ({elapsed_90m / max(1, total_samples):.2f} s/question)!")

    # =========================================================================
    # PHASE C: Aggregate Statistics & Bootstrap Confidence Intervals
    # =========================================================================
    print("Computing aggregate benchmark metrics and 95% Bootstrap Confidence Intervals...")
    n_total = len(raw_records)

    # 13.77M Baseline
    b13m_flags = [1 if r["baseline_13m"]["is_correct"] else 0 for r in raw_records]
    b13m_mean, b13m_lo, b13m_hi = compute_bootstrap_ci(b13m_flags)

    # 90M Greedy
    g90m_flags = [1 if r["greedy_90m"]["is_correct"] else 0 for r in raw_records]
    g90m_mean, g90m_lo, g90m_hi = compute_bootstrap_ci(g90m_flags)

    # Temp Curve Pass@1
    t00_flags = [1 if r["temp_curve"]["t00_correct"] else 0 for r in raw_records]
    t02_flags = [1 if r["temp_curve"]["t02_correct"] else 0 for r in raw_records]
    t04_flags = [1 if r["temp_curve"]["t04_pass1_correct"] else 0 for r in raw_records]
    t06_flags = [1 if r["temp_curve"]["t06_correct"] else 0 for r in raw_records]
    t08_flags = [1 if r["temp_curve"]["t08_pass1_correct"] else 0 for r in raw_records]

    # TTS T=0.4
    p04_k1_flags = [1 if r["tts_t04"]["pass_at_1"] else 0 for r in raw_records]
    p04_k3_flags = [1 if r["tts_t04"]["pass_at_3"] else 0 for r in raw_records]
    p04_k5_flags = [1 if r["tts_t04"]["pass_at_5"] else 0 for r in raw_records]
    v04_k1_flags = [1 if r["tts_t04"]["voting_k1_correct"] else 0 for r in raw_records]
    v04_k3_flags = [1 if r["tts_t04"]["voting_k3_correct"] else 0 for r in raw_records]
    v04_k5_flags = [1 if r["tts_t04"]["voting_k5_correct"] else 0 for r in raw_records]
    bon04_k1_flags = [1 if r["tts_t04"]["bon_combined_n1_correct"] else 0 for r in raw_records]
    bon04_k3_flags = [1 if r["tts_t04"]["bon_combined_n3_correct"] else 0 for r in raw_records]
    bon04_k5_flags = [1 if r["tts_t04"]["bon_combined_n5_correct"] else 0 for r in raw_records]

    # TTS T=0.8
    v08_k5_flags = [1 if r["tts_t08"]["voting_k5_correct"] else 0 for r in raw_records]
    p08_k5_flags = [1 if r["tts_t08"]["pass_at_5"] else 0 for r in raw_records]
    bon08_k5_flags = [1 if r["tts_t08"]["bon_combined_n5_correct"] else 0 for r in raw_records]

    # Verifier Ablation at T=0.4
    bon_fmt_flags = [1 if r["tts_t04"]["bon_format_n5_correct"] else 0 for r in raw_records]
    bon_arith_flags = [1 if r["tts_t04"]["bon_arith_n5_correct"] else 0 for r in raw_records]
    bon_consist_flags = [1 if r["tts_t04"]["bon_consist_n5_correct"] else 0 for r in raw_records]

    # Parser & Format metrics
    fmt_valid_cnt = sum(1 for r in raw_records if r["greedy_90m"]["format_compliance"].get("is_valid", False))
    unparseable_cnt = sum(1 for r in raw_records if r["greedy_90m"]["pred_answer"] is None)

    summary: Dict[str, Any] = {
        "dataset": "GSM8K Official Test Set",
        "total_samples": n_total,
        "elapsed_seconds_90m": elapsed_90m,
        "baseline_13m": {
            "greedy_acc": b13m_mean,
            "greedy_ci_95": [b13m_lo, b13m_hi],
        },
        "model_90m": {
            "greedy_acc": g90m_mean,
            "greedy_ci_95": [g90m_lo, g90m_hi],
            "relative_gain_over_13m": ((g90m_mean - b13m_mean) / b13m_mean * 100.0) if b13m_mean > 0 else 0.0,
        },
        "temperature_ablation_pass1": {
            "T=0.0": compute_bootstrap_ci(t00_flags)[0],
            "T=0.2": compute_bootstrap_ci(t02_flags)[0],
            "T=0.4": compute_bootstrap_ci(t04_flags)[0],
            "T=0.6": compute_bootstrap_ci(t06_flags)[0],
            "T=0.8": compute_bootstrap_ci(t08_flags)[0],
        },
        "test_time_scaling_optimal_t04": {
            "pass_at_1": compute_bootstrap_ci(p04_k1_flags)[0],
            "pass_at_3": compute_bootstrap_ci(p04_k3_flags)[0],
            "pass_at_5": compute_bootstrap_ci(p04_k5_flags)[0],
            "voting_k1": compute_bootstrap_ci(v04_k1_flags)[0],
            "voting_k3": compute_bootstrap_ci(v04_k3_flags)[0],
            "voting_k5": compute_bootstrap_ci(v04_k5_flags)[0],
            "bon_combined_n1": compute_bootstrap_ci(bon04_k1_flags)[0],
            "bon_combined_n3": compute_bootstrap_ci(bon04_k3_flags)[0],
            "bon_combined_n5": compute_bootstrap_ci(bon04_k5_flags)[0],
        },
        "test_time_scaling_baseline_t08": {
            "pass_at_1": compute_bootstrap_ci(t08_flags)[0],
            "pass_at_5": compute_bootstrap_ci(p08_k5_flags)[0],
            "voting_k5": compute_bootstrap_ci(v08_k5_flags)[0],
            "bon_combined_n5": compute_bootstrap_ci(bon08_k5_flags)[0],
        },
        "verifier_ablation_t04_n5": {
            "format_only": compute_bootstrap_ci(bon_fmt_flags)[0],
            "arithmetic_only": compute_bootstrap_ci(bon_arith_flags)[0],
            "consistency_only": compute_bootstrap_ci(bon_consist_flags)[0],
            "combined": compute_bootstrap_ci(bon04_k5_flags)[0],
        },
        "parser_diagnostics": {
            "format_compliance_rate": fmt_valid_cnt / max(1, n_total) * 100.0,
            "unparseable_rate": unparseable_cnt / max(1, n_total) * 100.0,
        },
    }

    # Save outputs
    raw_jsonl_path = os.path.join(output_dir, "gsm8k_test_raw_predictions.jsonl")
    with open(raw_jsonl_path, "w", encoding="utf-8") as f:
        for r in raw_records:
            f.write(json.dumps(r) + "\n")

    summary_json_path = os.path.join(output_dir, "phase7_summary_metrics.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n✅ Phase 7 Evaluation Complete!")
    print(f"  - Raw predictions: {raw_jsonl_path}")
    print(f"  - Summary metrics: {summary_json_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 7 Benchmark on GSM8K Test Set.")
    parser.add_argument("--config_13m", type=str, default="configs/model.yaml")
    parser.add_argument("--weights_13m", type=str, default="checkpoints/sft_M2_checkpoints/sft_cot_m0_500k_best_weights.pt")
    parser.add_argument("--config_90m", type=str, default="configs/model_90m.yaml")
    parser.add_argument("--weights_90m", type=str, default="checkpoints/sft_90m_cot/best_m2_90m_weights.pt")
    parser.add_argument("--test_file", type=str, default="data/processed/gsm8k_test.jsonl")
    parser.add_argument("--output_dir", type=str, default="results/phase7")
    parser.add_argument("--samples", type=int, default=1319)
    parser.add_argument("--allow_mock", action="store_true", help="Allow mock weights for offline testing")
    parser.add_argument("--skip_13m", action="store_true", help="Skip 13.77M baseline evaluation")
    args = parser.parse_args()

    run_phase7_benchmark(
        config_13m_path=args.config_13m,
        weights_13m_path=args.weights_13m,
        config_90m_path=args.config_90m,
        weights_90m_path=args.weights_90m,
        test_file=args.test_file,
        output_dir=args.output_dir,
        max_eval_samples=args.samples,
        allow_mock_weights_for_testing=args.allow_mock,
        skip_13m=args.skip_13m,
    )
