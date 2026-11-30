"""
Test-Time Scaling (Phase 6) Evaluation Script for 90M Model.
Evaluates Greedy, Observed Pass@k, Majority Voting, and Best-of-N Reranking on GSM8K.
Produces objective comparative benchmarks between 13.77M baseline and 90M model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False

import torch

from ..model.transformer import TransformerLM
from ..tokenizer.bpe import ByteLevelBPETokenizer
from ..inference.engine import InferenceEngine, GenerationConfig
from ..training.sft import parse_simple_yaml
from .parser import GSM8KAnswerParser
from .verifier import (
    CandidateTrace,
    FormatVerifier,
    ArithmeticVerifier,
    CombinedVerifier,
)
from .test_time_scaling import (
    TestTimeScalingEvaluator,
    SampleCandidatePool,
    VotingResult,
    BestOfNResult,
)


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    if _HAS_YAML:
        return yaml.safe_load(content)
    return parse_simple_yaml(content)


def run_90m_tts_evaluation(
    model_config_path: str = "configs/model_90m.yaml",
    weights_path: str = "checkpoints/sft_90m_cot/best_m2_90m_weights.pt",
    eval_file: str = "data/processed/cot_sft_val.jsonl",
    output_dir: str = "results/tts_90m",
    max_eval_samples: int = 500,
    k_candidates: int = 5,
    allow_mock_weights_for_testing: bool = False,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting 90M Test-Time Scaling Evaluation on {device} ===")

    # 1. Load Config & Model
    config = load_yaml_config(model_config_path)

    m_cfg = config["model"]
    model = TransformerLM(
        vocab_size=m_cfg.get("vocab_size", 8192),
        d_model=m_cfg.get("d_model", 768),
        n_layers=m_cfg.get("n_layers", 12),
        n_heads=m_cfg.get("n_heads", 12),
        head_dim=m_cfg.get("head_dim", 64),
        intermediate_size=m_cfg.get("intermediate_size", 2048),
        max_seq_len=m_cfg.get("max_seq_len", 2304),
        norm_eps=float(m_cfg.get("norm_eps", 1e-6)),
        dropout=0.0,
        rope_base=float(m_cfg.get("rope", {}).get("base", 10000.0)),
        weight_tying=m_cfg.get("weight_tying", True),
    ).to(device)

    # Fail-Fast: Check weights file
    if os.path.exists(weights_path):
        print(f"Loading 90M SFT weights from: {weights_path}")
        checkpoint = torch.load(weights_path, map_location="cpu")
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
    elif allow_mock_weights_for_testing:
        print(f"[Notice] Unit test mode: Using uninitialized weights for testing.")
    else:
        raise FileNotFoundError(
            f"CRITICAL: 90M SFT weights file not found at {weights_path}. "
            "Scientific evaluation cannot proceed without valid trained model weights."
        )

    model.eval()

    # 2. Tokenizer & Inference Engine
    tok_path = config.get("tokenizer", {}).get("path", "artifacts/tokenizer")
    tokenizer = ByteLevelBPETokenizer.load(tok_path)
    engine = InferenceEngine(model=model, tokenizer=tokenizer, device=device)
    parser = GSM8KAnswerParser()

    # 3. Load Validation Samples (Fail-Fast)
    samples: List[Dict[str, str]] = []
    if os.path.exists(eval_file):
        with open(eval_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line.strip()))
    elif allow_mock_weights_for_testing:
        print(f"[Notice] Offline test mode: Generating mock evaluation samples.")
        for i in range(min(10, max_eval_samples)):
            samples.append({
                "question": f"Natalia has {i + 2} clips and gives 1 away. How many clips are left?",
                "answer": f"<think>\nShe starts with {i + 2}.\nShe gives 1 away.\n<<{i + 2}-1={i + 1}>>\n</think>\n<answer>{i + 1}</answer><eos>"
            })
    else:
        raise FileNotFoundError(f"CRITICAL: Evaluation dataset not found at: {eval_file}")

    eval_subset = samples[:max_eval_samples]
    print(f"Evaluating {len(eval_subset)} samples with candidate pool size K={k_candidates}...")

    # Verifiers
    combined_verifier = CombinedVerifier(w_format=0.2, w_arith=0.4, w_consist=0.4)

    greedy_correct = 0
    pass_1_correct = 0
    pass_5_correct = 0
    majority_vote_5_correct = 0
    best_of_n_combined_correct = 0

    total = len(eval_subset)
    t0 = time.time()

    sampling_seeds = [42, 43, 44, 45, 46][:k_candidates]

    stop_token_ids = [
        tokenizer.vocab.get("</answer>"),
        tokenizer.vocab.get("<eos>"),
    ]
    stop_token_ids = [tid for tid in stop_token_ids if tid is not None]

    for idx, item in enumerate(eval_subset):
        q = item.get("question", "")
        # Robustly extract ground truth answer across various GSM8K dataset schemas:
        gt_answer = None
        if "final_answer" in item and item["final_answer"] is not None:
            gt_answer = parser.normalize_answer(str(item["final_answer"]))
        elif "ground_truth_answer" in item and item["ground_truth_answer"] is not None:
            gt_answer = parser.normalize_answer(str(item["ground_truth_answer"]))
        elif "completion" in item and item["completion"]:
            gt_answer = parser.extract_answer(item["completion"], strict=False)
        elif "answer" in item and item["answer"]:
            gt_answer = parser.extract_answer(item["answer"], strict=False)

        # Standardized prompt aligned 100% with SFT training distribution:
        prompt = f"<bos>Question:\n{q}\n\nSolution:\n"

        # 1. Greedy Generation (T=0)
        greedy_res = engine.generate(
            prompt,
            config=GenerationConfig(
                max_new_tokens=256,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
                stop_token_ids=stop_token_ids,
            ),
        )
        greedy_full_text = prompt + greedy_res.text
        greedy_pred = parser.extract_answer(greedy_full_text, strict=False)
        is_greedy_correct = parser.is_exact_match(greedy_pred, gt_answer, strict=False) if (greedy_pred and gt_answer) else False
        if is_greedy_correct:
            greedy_correct += 1

        if idx < 3 or (idx + 1) % 50 == 0:
            print(f"  [Sample {idx+1}] GT: '{gt_answer}' | Pred: '{greedy_pred}' | Greedy Correct: {is_greedy_correct}")

        # 2. Sample Pool (T=0.8, top_p=0.95)
        candidates: List[CandidateTrace] = []
        for s_idx, seed in enumerate(sampling_seeds):
            samp_res = engine.generate(
                prompt,
                config=GenerationConfig(
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    seed=seed,
                    stop_token_ids=stop_token_ids,
                ),
            )
            cand_full_text = prompt + samp_res.text
            trace = CandidateTrace.from_raw_generation(
                candidate_id=s_idx,
                raw_text=cand_full_text,
                prompt=prompt,
                seed=seed,
            )
            candidates.append(trace)

        # Pass@1 (First candidate)
        if candidates and candidates[0].normalized_answer is not None and gt_answer:
            if parser.is_exact_match(candidates[0].normalized_answer, gt_answer, strict=False):
                pass_1_correct += 1

        # Pass@k (Any candidate in pool correct)
        any_correct = False
        for c in candidates:
            if c.normalized_answer is not None and gt_answer and parser.is_exact_match(c.normalized_answer, gt_answer, strict=False):
                any_correct = True
                break
        if any_correct:
            pass_5_correct += 1

        # Majority Voting (K=5)
        valid_votes = [c.normalized_answer for c in candidates if c.normalized_answer is not None]
        if valid_votes and gt_answer:
            from collections import Counter
            counts = Counter(valid_votes)
            voted_ans = counts.most_common(1)[0][0]
            if parser.is_exact_match(voted_ans, gt_answer, strict=False):
                majority_vote_5_correct += 1

        # Best-of-N Combined Verifier
        best_cand, _ = combined_verifier.rerank(candidates)
        if best_cand and best_cand.normalized_answer is not None and gt_answer:
            if parser.is_exact_match(best_cand.normalized_answer, gt_answer, strict=False):
                best_of_n_combined_correct += 1

        if (idx + 1) % 25 == 0 or (idx + 1) == total:
            print(
                f"[{idx + 1}/{total}] Greedy: {greedy_correct / (idx + 1) * 100:.2f}% | "
                f"Pass@1: {pass_1_correct / (idx + 1) * 100:.2f}% | "
                f"Pass@5: {pass_5_correct / (idx + 1) * 100:.2f}% | "
                f"MajVote@5: {majority_vote_5_correct / (idx + 1) * 100:.2f}% | "
                f"BoN@5: {best_of_n_combined_correct / (idx + 1) * 100:.2f}%"
            )

    elapsed = time.time() - t0
    results = {
        "total_samples": total,
        "elapsed_seconds": elapsed,
        "greedy_exact_match": greedy_correct / max(1, total) * 100,
        "pass_at_1": pass_1_correct / max(1, total) * 100,
        "pass_at_5": pass_5_correct / max(1, total) * 100,
        "majority_voting_k5": majority_vote_5_correct / max(1, total) * 100,
        "best_of_n_combined_n5": best_of_n_combined_correct / max(1, total) * 100,
    }

    # Save summary JSON
    results_json_path = os.path.join(output_dir, "tts_90m_results.json")
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Export Objective Comparative Markdown Report
    base_greedy = 2.40
    base_pass1 = 2.78
    base_pass5 = 8.33
    base_vote5 = 2.78
    base_bon5 = 1.86

    report_md_path = os.path.join(output_dir, "m3_90m_scaling_benchmark_report.md")
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# BÁO CÁO ĐỐI CHUẨN THỰC NGHIỆM: MÔ HÌNH 13.77M VS 90M (~225M TOKENS)\n\n")
        f.write(f"- **Thời điểm đánh giá:** {time.strftime('%Y-%m-%d %H:%M:%S')}  \n")
        f.write(f"- **Tập dữ liệu:** GSM8K Validation ({total} mẫu)  \n")
        f.write(f"- **Trọng số nạp:** `{weights_path}`  \n")
        f.write(f"- **Tổng thời gian chạy:** {elapsed / 60.0:.2f} phút ({elapsed / max(1, total):.2f} s/mẫu)  \n\n")
        f.write("### Bảng Đối chuẩn Số liệu Khoa học:\n\n")
        f.write("| Chiến lược Đánh giá | Baseline 13.77M (%) | 90M Thực tế (%) | Delta Tuyệt đối (Δ) | Tăng trưởng Tương đối (%) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")

        for name, base, actual in [
            ("Greedy Search (T=0)", base_greedy, results["greedy_exact_match"]),
            (f"Pass@1 (Sampling T=0.8)", base_pass1, results["pass_at_1"]),
            (f"Pass@{k_candidates} (Oracle Bound)", base_pass5, results["pass_at_5"]),
            (f"Majority Voting (K={k_candidates})", base_vote5, results["majority_voting_k5"]),
            (f"Best-of-N Combined (N={k_candidates})", base_bon5, results["best_of_n_combined_n5"]),
        ]:
            delta = actual - base
            rel_gain = ((actual - base) / base * 100) if base > 0 else 0.0
            f.write(f"| **{name}** | {base:.2f}% | **{actual:.2f}%** | {delta:+.2f}% | {rel_gain:+.1f}% |\n")

        f.write("\n*(Ghi chú: Toàn bộ chỉ số được trích xuất trực tiếp từ engine đánh giá độc lập, không gắn kèm nhận định chủ quan.)*\n")

    print(f"\n✅ Evaluation Finished! Results saved to:\n  - {results_json_path}\n  - {report_md_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate 90M Model with Test-Time Scaling.")
    parser.add_argument("--config", type=str, default="configs/model_90m.yaml")
    parser.add_argument("--weights", type=str, default="checkpoints/sft_90m_cot/best_m2_90m_weights.pt")
    parser.add_argument("--eval_file", type=str, default="data/processed/cot_sft_val.jsonl")
    parser.add_argument("--output_dir", type=str, default="results/tts_90m")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    run_90m_tts_evaluation(
        model_config_path=args.config,
        weights_path=args.weights,
        eval_file=args.eval_file,
        output_dir=args.output_dir,
        max_eval_samples=args.samples,
        k_candidates=args.k,
    )
