"""
Test-Time Scaling (TTS) Module for Direction C (Reasoning & Test-Time Compute).

Implements Phase 6 (Milestone 3) Scientific Guarantees:
1. Greedy Baseline (argmax, N=1, temperature=0.0):
   - Measures deterministic accuracy, latency, and token count.
2. Majority Voting (Self-Consistency, Wang et al.):
   - Candidate pool size K in {1, 3, 5} sampled with temperature=0.8, top_p=0.95.
   - Evaluates prefixes K=1, 3, 5 from a single shared candidate pool.
   - Pure baseline tie-breaking: first-seen candidate in the fixed pool order (§1.4.6).
   - Strict vs Flexible voting decoupled cleanly: strict only votes on valid strict <answer> tags.
   - Invalid candidates never win; if all candidates are invalid, returns None/incorrect.
3. Best-of-N Reranking with Multi-Tier Verifiers (Cobbe et al., Lightman et al.):
   - Uses the EXACT SAME candidate pool as voting to measure pure selection gain vs scaling gain.
   - Invalid candidates are filtered out first so they never win over valid answers.
   - Reranks across N in {1, 3, 5} using Format, Arithmetic, and Combined verifiers.
   - Deterministic tie-breaking: first-seen candidate.
   - Verifiers NEVER access ground truth (zero data leakage).
4. Observed Pass@k:
   - Evaluates the fraction of problems where at least 1 of the k candidates is correct.
   - Upper bound on candidate pool coverage, distinct from voting accuracy.
5. Real-Time TensorBoard & Granular JSONL / CSV Logging:
   - Supports live periodic logging of running curves during evaluation.
   - Exports full candidate traces and complete selection decisions for each strategy to CSV and JSONL.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import torch

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from ..inference.engine import InferenceEngine, GenerationConfig, GenerationResult
from ..tokenizer.bpe import ByteLevelBPETokenizer
from .parser import GSM8KAnswerParser
from .verifier import (
    BaseVerifier,
    CandidateTrace,
    FormatVerifier,
    ArithmeticVerifier,
    ConsistencyVerifier,
    CombinedVerifier,
)


@dataclass
class VotingResult:
    """Result of majority voting on a candidate prefix."""
    k: int
    selected_answer: Optional[str]
    is_correct: bool
    vote_counts: Dict[str, int]
    total_valid_votes: int
    total_candidates: int
    selected_candidate_idx: Optional[int]
    is_tie: bool


@dataclass
class BestOfNResult:
    """Result of Best-of-N reranking on a candidate prefix."""
    n: int
    verifier_name: str
    selected_candidate: Optional[CandidateTrace]
    selected_answer: Optional[str]
    is_correct: bool
    score: float
    selected_candidate_idx: Optional[int]


@dataclass
class SampleCandidatePool:
    """Stores all candidate traces for a single question along with greedy baseline."""
    sample_id: int
    question: str
    ground_truth: str
    greedy_candidate: Optional[CandidateTrace] = None
    candidates: List[CandidateTrace] = field(default_factory=list)

    def get_prefix(self, count: int) -> List[CandidateTrace]:
        """Returns the first `count` candidates from the fixed pool."""
        return self.candidates[:count]

    def pass_at_k(self, k: int, strict: bool = True) -> bool:
        """
        True if AT LEAST ONE candidate in the first k candidates is correct.
        Upper bound on candidate pool coverage.
        """
        prefix = self.get_prefix(k)
        for cand in prefix:
            ans_to_check = cand.strict_answer if strict else cand.normalized_answer
            if ans_to_check is not None and GSM8KAnswerParser.is_exact_match(
                ans_to_check, self.ground_truth, strict=strict
            ):
                return True
        return False

    def majority_vote(self, k: int, strict: bool = True) -> VotingResult:
        """
        Majority voting over the first k candidates.
        Pure baseline tie-breaker: candidate appearing earliest in the fixed pool order (§1.4.6).
        Invalid candidates cannot be selected.

        Decoupled Strict vs Flexible voting:
        - strict=True: Only candidates with valid matching <answer>...</answer> tags can vote.
        - strict=False: All candidates with valid extractable Decimal answers can vote.
        """
        prefix = self.get_prefix(k)
        if not prefix:
            return VotingResult(
                k=k,
                selected_answer=None,
                is_correct=False,
                vote_counts={},
                total_valid_votes=0,
                total_candidates=0,
                selected_candidate_idx=None,
                is_tie=False,
            )

        # Collect valid votes based on strictness
        valid_cands: List[Tuple[int, CandidateTrace, str]] = []
        for idx, cand in enumerate(prefix):
            if strict:
                if cand.strict_answer is not None:
                    norm = GSM8KAnswerParser.normalize_strict_answer(cand.strict_answer)
                    if norm is not None:
                        valid_cands.append((idx, cand, norm))
            else:
                if cand.is_valid_answer and cand.normalized_answer is not None:
                    valid_cands.append((idx, cand, cand.normalized_answer))

        if not valid_cands:
            # All candidates in prefix are unparsable or invalid under the selected criteria
            return VotingResult(
                k=k,
                selected_answer=None,
                is_correct=False,
                vote_counts={},
                total_valid_votes=0,
                total_candidates=len(prefix),
                selected_candidate_idx=None,
                is_tie=False,
            )

        # Count frequencies of normalized answers
        counts = Counter(ans for _, _, ans in valid_cands)
        max_vote = max(counts.values())

        # Find candidate answers achieving max_vote
        tied_answers = {ans for ans, cnt in counts.items() if cnt == max_vote}
        is_tie = len(tied_answers) > 1

        # Tie-breaker: earliest candidate in pool order matching one of the top answers
        selected_cand_idx: Optional[int] = None
        selected_answer: Optional[str] = None

        for orig_idx, c, norm_ans in valid_cands:
            if norm_ans in tied_answers:
                selected_cand_idx = orig_idx
                selected_answer = norm_ans
                break

        is_correct = False
        if selected_answer is not None:
            is_correct = GSM8KAnswerParser.is_exact_match(
                selected_answer, self.ground_truth, strict=strict
            )

        return VotingResult(
            k=k,
            selected_answer=selected_answer,
            is_correct=is_correct,
            vote_counts=dict(counts),
            total_valid_votes=len(valid_cands),
            total_candidates=len(prefix),
            selected_candidate_idx=selected_cand_idx,
            is_tie=is_tie,
        )

    def best_of_n(
        self,
        n: int,
        verifier: BaseVerifier,
        strict: bool = True,
    ) -> BestOfNResult:
        """
        Best-of-N reranking over the first n candidates using the provided verifier.
        Deterministic tie-breaker: earliest candidate in pool order.
        Strict Guarantee: Invalid candidates are filtered out first inside verifier.rerank().
        """
        prefix = self.get_prefix(n)
        v_name = verifier.__class__.__name__

        if not prefix:
            return BestOfNResult(
                n=n,
                verifier_name=v_name,
                selected_candidate=None,
                selected_answer=None,
                is_correct=False,
                score=-1.0,
                selected_candidate_idx=None,
            )

        best_cand, ranked = verifier.rerank(prefix)

        if best_cand is None:
            return BestOfNResult(
                n=n,
                verifier_name=v_name,
                selected_candidate=None,
                selected_answer=None,
                is_correct=False,
                score=-1.0,
                selected_candidate_idx=None,
            )

        ans_to_check = best_cand.strict_answer if strict else best_cand.normalized_answer
        is_correct = False
        if ans_to_check is not None:
            is_correct = GSM8KAnswerParser.is_exact_match(
                ans_to_check, self.ground_truth, strict=strict
            )

        score = ranked[0][1] if ranked else 0.0
        orig_idx = prefix.index(best_cand) if best_cand in prefix else None

        return BestOfNResult(
            n=n,
            verifier_name=v_name,
            selected_candidate=best_cand,
            selected_answer=best_cand.normalized_answer,
            is_correct=is_correct,
            score=score,
            selected_candidate_idx=orig_idx,
        )


@dataclass
class TestTimeScalingResult:
    """Aggregated evaluation metrics for test-time scaling strategies across K/N in {1, 3, 5}."""
    total_samples: int
    k_values: List[int]

    # Greedy Baseline Metrics
    greedy_strict_acc: float = 0.0
    greedy_flexible_acc: float = 0.0
    greedy_avg_tokens: float = 0.0
    greedy_avg_latency_s: float = 0.0
    greedy_format_rate: float = 0.0

    # Test-time scaling curves: dict mapped by k
    pass_at_k: Dict[int, float] = field(default_factory=dict)
    voting_strict_acc: Dict[int, float] = field(default_factory=dict)
    voting_flexible_acc: Dict[int, float] = field(default_factory=dict)

    # Best-of-N variants
    best_of_n_format_acc: Dict[int, float] = field(default_factory=dict)
    best_of_n_arithmetic_acc: Dict[int, float] = field(default_factory=dict)
    best_of_n_combined_acc: Dict[int, float] = field(default_factory=dict)

    # Compute resource scaling
    avg_tokens_by_k: Dict[int, float] = field(default_factory=dict)
    avg_latency_by_k: Dict[int, float] = field(default_factory=dict)

    # Detailed candidate pools
    pools: List[SampleCandidatePool] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        """Provides a structured dictionary summary of all test-time scaling metrics."""
        return {
            "total_samples": self.total_samples,
            "greedy_baseline": {
                "strict_exact_match": round(self.greedy_strict_acc * 100, 2),
                "flexible_exact_match": round(self.greedy_flexible_acc * 100, 2),
                "format_compliance_rate": round(self.greedy_format_rate * 100, 2),
                "avg_tokens": round(self.greedy_avg_tokens, 2),
                "avg_latency_s": round(self.greedy_avg_latency_s, 4),
            },
            "majority_voting": {
                f"K={k}": {
                    "strict_acc": round(self.voting_strict_acc.get(k, 0.0) * 100, 2),
                    "flexible_acc": round(self.voting_flexible_acc.get(k, 0.0) * 100, 2),
                    "observed_pass_at_k": round(self.pass_at_k.get(k, 0.0) * 100, 2),
                    "avg_tokens": round(self.avg_tokens_by_k.get(k, 0.0), 2),
                    "avg_latency_s": round(self.avg_latency_by_k.get(k, 0.0), 4),
                }
                for k in self.k_values
            },
            "best_of_n": {
                "format": {
                    f"N={k}": round(self.best_of_n_format_acc.get(k, 0.0) * 100, 2)
                    for k in self.k_values
                },
                "arithmetic": {
                    f"N={k}": round(self.best_of_n_arithmetic_acc.get(k, 0.0) * 100, 2)
                    for k in self.k_values
                },
                "combined": {
                    f"N={k}": round(self.best_of_n_combined_acc.get(k, 0.0) * 100, 2)
                    for k in self.k_values
                },
            },
        }

    def print_comparison_table(self) -> None:
        """Prints a scientific Markdown table comparing all decoding strategies."""
        print("\n" + "=" * 90)
        print("📊 TEST-TIME SCALING BENCHMARK RESULTS (GSM8K)")
        print("=" * 90)
        print(f"Total Samples Evaluated: {self.total_samples}")
        print("-" * 90)
        print(f"Greedy Baseline: {self.greedy_strict_acc*100:.2f}% (Strict) | {self.greedy_flexible_acc*100:.2f}% (Flex) | Avg Tokens: {self.greedy_avg_tokens:.1f} | Latency: {self.greedy_avg_latency_s:.3f}s")
        print("-" * 90)
        header = f"{'Strategy / Budget':<26} | " + " | ".join(f"K={k:<5}" for k in self.k_values)
        print(header)
        print("-" * len(header))

        row_pass = f"{'Observed Pass@k (Bound)':<26} | " + " | ".join(f"{self.pass_at_k.get(k, 0.0)*100:5.2f}%" for k in self.k_values)
        print(row_pass)

        row_vote_s = f"{'Majority Voting (Strict)':<26} | " + " | ".join(f"{self.voting_strict_acc.get(k, 0.0)*100:5.2f}%" for k in self.k_values)
        print(row_vote_s)

        row_vote_f = f"{'Majority Voting (Flex)':<26} | " + " | ".join(f"{self.voting_flexible_acc.get(k, 0.0)*100:5.2f}%" for k in self.k_values)
        print(row_vote_f)

        row_bon_f = f"{'Best-of-N (Format)':<26} | " + " | ".join(f"{self.best_of_n_format_acc.get(k, 0.0)*100:5.2f}%" for k in self.k_values)
        print(row_bon_f)

        row_bon_a = f"{'Best-of-N (Arithmetic)':<26} | " + " | ".join(f"{self.best_of_n_arithmetic_acc.get(k, 0.0)*100:5.2f}%" for k in self.k_values)
        print(row_bon_a)

        row_bon_c = f"{'Best-of-N (Combined)':<26} | " + " | ".join(f"{self.best_of_n_combined_acc.get(k, 0.0)*100:5.2f}%" for k in self.k_values)
        print(row_bon_c)

        print("-" * len(header))
        row_tok = f"{'Cumulative Tokens':<26} | " + " | ".join(f"{self.avg_tokens_by_k.get(k, 0.0):6.1f}" for k in self.k_values)
        print(row_tok)

        row_lat = f"{'Cumulative Latency (s)':<26} | " + " | ".join(f"{self.avg_latency_by_k.get(k, 0.0):6.3f}s" for k in self.k_values)
        print(row_lat)
        print("=" * 90 + "\n")

    def export_csv(self, filepath: str) -> None:
        """
        Exports the summary metrics table to CSV format with explicit match_mode.
        Strict and flexible metrics are explicitly separated to prevent unfair comparisons.
        """
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("metric,strategy,k_or_n,match_mode,accuracy,observed_pass_at_k,cumulative_tokens,cumulative_latency_s\n")
            # Greedy rows (Strict and Flexible separated; observed_pass_at_k is empty for Greedy baseline)
            f.write(f"exact_match,greedy,1,strict,{self.greedy_strict_acc:.4f},,{self.greedy_avg_tokens:.2f},{self.greedy_avg_latency_s:.4f}\n")
            f.write(f"exact_match,greedy,1,flexible,{self.greedy_flexible_acc:.4f},,{self.greedy_avg_tokens:.2f},{self.greedy_avg_latency_s:.4f}\n")
            for k in self.k_values:
                pass_k_val = f"{self.pass_at_k.get(k, 0.0):.4f}"
                tok_val = f"{self.avg_tokens_by_k.get(k, 0.0):.2f}"
                lat_val = f"{self.avg_latency_by_k.get(k, 0.0):.4f}"
                f.write(f"exact_match,majority_voting,{k},strict,{self.voting_strict_acc.get(k, 0.0):.4f},{pass_k_val},{tok_val},{lat_val}\n")
                f.write(f"exact_match,majority_voting,{k},flexible,{self.voting_flexible_acc.get(k, 0.0):.4f},{pass_k_val},{tok_val},{lat_val}\n")
                f.write(f"exact_match,best_of_n_format,{k},flexible,{self.best_of_n_format_acc.get(k, 0.0):.4f},{pass_k_val},{tok_val},{lat_val}\n")
                f.write(f"exact_match,best_of_n_arithmetic,{k},flexible,{self.best_of_n_arithmetic_acc.get(k, 0.0):.4f},{pass_k_val},{tok_val},{lat_val}\n")
                f.write(f"exact_match,best_of_n_combined,{k},flexible,{self.best_of_n_combined_acc.get(k, 0.0):.4f},{pass_k_val},{tok_val},{lat_val}\n")
        print(f"Exported metrics CSV to: {filepath}")

    def export_jsonl(self, filepath: str) -> None:
        """Exports full candidate traces, prediction decisions, and verification scores to JSONL."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        fmt_ver = FormatVerifier()
        arith_ver = ArithmeticVerifier()
        comb_ver = CombinedVerifier()

        with open(filepath, "w", encoding="utf-8") as f:
            for pool in self.pools:
                greedy_norm = pool.greedy_candidate.normalized_answer if pool.greedy_candidate else None
                greedy_correct = GSM8KAnswerParser.is_exact_match(
                    greedy_norm, pool.ground_truth, strict=False
                ) if (pool.greedy_candidate and pool.greedy_candidate.is_valid_answer) else False

                record = {
                    "sample_id": pool.sample_id,
                    "question": pool.question,
                    "ground_truth": pool.ground_truth,
                    "decisions": {
                        "greedy": {
                            "selected_answer": greedy_norm,
                            "is_correct": greedy_correct,
                            "generated_tokens": pool.greedy_candidate.generated_tokens if pool.greedy_candidate else 0,
                            "latency_s": round(pool.greedy_candidate.latency_s, 4) if pool.greedy_candidate else 0.0,
                        },
                        "majority_voting": {
                            f"K={k}": {
                                "selected_answer": pool.majority_vote(k, strict=False).selected_answer,
                                "is_correct": pool.majority_vote(k, strict=False).is_correct,
                                "selected_candidate_idx": pool.majority_vote(k, strict=False).selected_candidate_idx,
                                "vote_counts": pool.majority_vote(k, strict=False).vote_counts,
                            }
                            for k in self.k_values
                        },
                        "best_of_n": {
                            "format": {
                                f"N={k}": {
                                    "selected_answer": pool.best_of_n(k, fmt_ver, strict=False).selected_answer,
                                    "is_correct": pool.best_of_n(k, fmt_ver, strict=False).is_correct,
                                    "score": round(pool.best_of_n(k, fmt_ver, strict=False).score, 4),
                                    "selected_candidate_idx": pool.best_of_n(k, fmt_ver, strict=False).selected_candidate_idx,
                                }
                                for k in self.k_values
                            },
                            "arithmetic": {
                                f"N={k}": {
                                    "selected_answer": pool.best_of_n(k, arith_ver, strict=False).selected_answer,
                                    "is_correct": pool.best_of_n(k, arith_ver, strict=False).is_correct,
                                    "score": round(pool.best_of_n(k, arith_ver, strict=False).score, 4),
                                    "selected_candidate_idx": pool.best_of_n(k, arith_ver, strict=False).selected_candidate_idx,
                                }
                                for k in self.k_values
                            },
                            "combined": {
                                f"N={k}": {
                                    "selected_answer": pool.best_of_n(k, comb_ver, strict=False).selected_answer,
                                    "is_correct": pool.best_of_n(k, comb_ver, strict=False).is_correct,
                                    "score": round(pool.best_of_n(k, comb_ver, strict=False).score, 4),
                                    "selected_candidate_idx": pool.best_of_n(k, comb_ver, strict=False).selected_candidate_idx,
                                }
                                for k in self.k_values
                            },
                        },
                        "observed_pass_at_k": {
                            f"K={k}": pool.pass_at_k(k, strict=False)
                            for k in self.k_values
                        },
                    },
                    "greedy": {
                        "raw_text": pool.greedy_candidate.raw_text if pool.greedy_candidate else "",
                        "strict_answer": pool.greedy_candidate.strict_answer if pool.greedy_candidate else None,
                        "normalized_answer": greedy_norm,
                        "is_valid": pool.greedy_candidate.is_valid_answer if pool.greedy_candidate else False,
                        "generated_tokens": pool.greedy_candidate.generated_tokens if pool.greedy_candidate else 0,
                    },
                    "candidates": [
                        {
                            "candidate_id": c.candidate_id,
                            "seed": c.seed,
                            "raw_text": c.raw_text,
                            "strict_answer": c.strict_answer,
                            "normalized_answer": c.normalized_answer,
                            "is_valid": c.is_valid_answer,
                            "generated_tokens": c.generated_tokens,
                            "scores": {k_score: round(v_score, 4) for k_score, v_score in c.scores.items()},
                        }
                        for c in pool.candidates
                    ],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Exported candidate JSONL to: {filepath}")

    def log_to_tensorboard(
        self,
        writer: Any,
        global_step: int = 0,
        prefix: str = "TestTimeScaling",
    ) -> None:
        """
        Logs all test-time scaling metrics and scaling curves directly to TensorBoard.
        """
        if writer is None:
            return

        # Greedy scalars
        writer.add_scalar(f"{prefix}/Greedy_Strict_Acc", self.greedy_strict_acc, global_step)
        writer.add_scalar(f"{prefix}/Greedy_Flexible_Acc", self.greedy_flexible_acc, global_step)
        writer.add_scalar(f"{prefix}/Greedy_Format_Rate", self.greedy_format_rate, global_step)
        writer.add_scalar(f"{prefix}/Greedy_Avg_Tokens", self.greedy_avg_tokens, global_step)
        writer.add_scalar(f"{prefix}/Greedy_Avg_Latency_s", self.greedy_avg_latency_s, global_step)

        # Scaling curves mapped across K values
        for k in self.k_values:
            writer.add_scalar(f"{prefix}/Pass_at_k", self.pass_at_k.get(k, 0.0), k)
            writer.add_scalar(f"{prefix}/Voting_Strict_Acc", self.voting_strict_acc.get(k, 0.0), k)
            writer.add_scalar(f"{prefix}/Voting_Flexible_Acc", self.voting_flexible_acc.get(k, 0.0), k)
            writer.add_scalar(f"{prefix}/BestOfN_Format_Acc", self.best_of_n_format_acc.get(k, 0.0), k)
            writer.add_scalar(f"{prefix}/BestOfN_Arithmetic_Acc", self.best_of_n_arithmetic_acc.get(k, 0.0), k)
            writer.add_scalar(f"{prefix}/BestOfN_Combined_Acc", self.best_of_n_combined_acc.get(k, 0.0), k)
            writer.add_scalar(f"{prefix}/Avg_Cumulative_Tokens", self.avg_tokens_by_k.get(k, 0.0), k)
            writer.add_scalar(f"{prefix}/Avg_Cumulative_Latency_s", self.avg_latency_by_k.get(k, 0.0), k)

        writer.flush()


class TestTimeScalingEvaluator:
    """
    Executes full Test-Time Scaling evaluation on GSM8K samples.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        tokenizer: ByteLevelBPETokenizer,
        k_values: Sequence[int] = (1, 3, 5),
        candidate_seeds: Sequence[int] = (42, 43, 44, 45, 46),
        combined_weights: Tuple[float, float, float] = (0.2, 0.4, 0.4),
    ):
        self.engine = engine
        self.tokenizer = tokenizer
        self.k_values = sorted(list(set(k_values)))
        self.candidate_seeds = list(candidate_seeds)

        # Stop token resolution
        stop_tokens: List[int] = []
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is None and hasattr(tokenizer, "special_tokens"):
            eos_id = tokenizer.special_tokens.get("<eos>")
        if eos_id is not None:
            stop_tokens.append(eos_id)

        ans_end_id = None
        if hasattr(tokenizer, "special_tokens"):
            ans_end_id = tokenizer.special_tokens.get("</answer>")
        if ans_end_id is not None:
            stop_tokens.append(ans_end_id)

        self.stop_token_ids = stop_tokens

        # Initialize verifier suite
        self.format_verifier = FormatVerifier()
        self.arith_verifier = ArithmeticVerifier()
        self.combined_verifier = CombinedVerifier(
            w_format=combined_weights[0],
            w_arith=combined_weights[1],
            w_consist=combined_weights[2],
        )

    def evaluate_sample_pool(
        self,
        sample: Dict[str, Any],
        sample_id: int,
        max_new_tokens: int = 256,
        sampling_temperature: float = 0.8,
        sampling_top_p: float = 0.95,
        use_cache: bool = True,
    ) -> SampleCandidatePool:
        """
        Generates 1 greedy response and max(k_values) sampled candidates for a single sample.
        Explicitly synchronizes CUDA before and after generation to ensure accurate timing.
        """
        question = sample.get("question", "")
        gt_raw = sample.get("final_answer", sample.get("answer", sample.get("ground_truth_answer", "")))
        if "####" in str(gt_raw):
            gt_answer = str(gt_raw).rsplit("####", 1)[-1].strip()
        else:
            gt_answer = str(gt_raw).strip()

        prompt_text = f"<bos>Question:\n{question}\n\nSolution:\n"
        max_k = max(self.k_values)
        is_cuda = self.engine.device.type == "cuda"

        # 1. Greedy candidate (argmax, T=0)
        greedy_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
            temperature=0.0,
            do_sample=False,
            stop_token_ids=self.stop_token_ids,
        )
        if is_cuda:
            torch.cuda.synchronize(self.engine.device)
        t0 = time.perf_counter()
        greedy_gen = self.engine.generate(prompt_text, config=greedy_config)
        if is_cuda:
            torch.cuda.synchronize(self.engine.device)
        greedy_lat = time.perf_counter() - t0

        greedy_text = greedy_gen.generated_text or ""
        if not greedy_text and greedy_gen.generated_ids:
            try:
                greedy_text = self.tokenizer.decode(greedy_gen.generated_ids)
            except Exception:
                greedy_text = ""

        greedy_reas_tokens = 0
        reas_txt = GSM8KAnswerParser.extract_reasoning(greedy_text)
        if reas_txt:
            greedy_reas_tokens = len(self.tokenizer.encode(reas_txt, add_bos=False, add_eos=False))

        greedy_cand = CandidateTrace.from_raw_generation(
            candidate_id=0,
            raw_text=greedy_text,
            prompt=prompt_text,
            seed=None,
            reasoning_tokens=greedy_reas_tokens,
            generated_tokens=len(greedy_gen.generated_ids),
            latency_s=greedy_lat,
        )

        # 2. Sampled candidate pool (T=0.8, p=0.95, seeds 42, 43, 44, ...)
        sampled_candidates: List[CandidateTrace] = []
        for cand_idx in range(max_k):
            seed = self.candidate_seeds[cand_idx] if cand_idx < len(self.candidate_seeds) else 42 + cand_idx
            sample_config = GenerationConfig(
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                temperature=sampling_temperature,
                top_p=sampling_top_p,
                do_sample=True,
                seed=seed,
                stop_token_ids=self.stop_token_ids,
            )
            if is_cuda:
                torch.cuda.synchronize(self.engine.device)
            t_s = time.perf_counter()
            s_gen = self.engine.generate(prompt_text, config=sample_config)
            if is_cuda:
                torch.cuda.synchronize(self.engine.device)
            s_lat = time.perf_counter() - t_s

            s_text = s_gen.generated_text or ""
            if not s_text and s_gen.generated_ids:
                try:
                    s_text = self.tokenizer.decode(s_gen.generated_ids)
                except Exception:
                    s_text = ""

            s_reas_tokens = 0
            s_reas_txt = GSM8KAnswerParser.extract_reasoning(s_text)
            if s_reas_txt:
                s_reas_tokens = len(self.tokenizer.encode(s_reas_txt, add_bos=False, add_eos=False))

            cand = CandidateTrace.from_raw_generation(
                candidate_id=cand_idx,
                raw_text=s_text,
                prompt=prompt_text,
                seed=seed,
                reasoning_tokens=s_reas_tokens,
                generated_tokens=len(s_gen.generated_ids),
                latency_s=s_lat,
            )
            sampled_candidates.append(cand)

        return SampleCandidatePool(
            sample_id=sample_id,
            question=question,
            ground_truth=gt_answer,
            greedy_candidate=greedy_cand,
            candidates=sampled_candidates,
        )

    def evaluate_all(
        self,
        samples: List[Dict[str, Any]],
        max_samples: Optional[int] = None,
        max_new_tokens: int = 256,
        sampling_temperature: float = 0.8,
        sampling_top_p: float = 0.95,
        use_cache: bool = True,
        verbose: bool = True,
        log_writer: Optional[Any] = None,
        log_interval: int = 10,
        tb_prefix: str = "TestTimeScaling_Running",
    ) -> TestTimeScalingResult:
        """
        Runs comprehensive test-time scaling evaluation across all given samples.
        Supports live periodic logging of running curves to TensorBoard.
        """
        if max_samples is not None:
            samples = samples[:max_samples]

        total = len(samples)
        if total == 0:
            return TestTimeScalingResult(total_samples=0, k_values=self.k_values)

        pools: List[SampleCandidatePool] = []
        for i, s in enumerate(samples):
            pool = self.evaluate_sample_pool(
                sample=s,
                sample_id=i,
                max_new_tokens=max_new_tokens,
                sampling_temperature=sampling_temperature,
                sampling_top_p=sampling_top_p,
                use_cache=use_cache,
            )
            pools.append(pool)

            # Live Periodic TensorBoard Logging
            if log_writer is not None and ((i + 1) % log_interval == 0 or (i + 1) == total):
                running_res = self.compute_metrics_from_pools(pools)
                running_res.log_to_tensorboard(log_writer, global_step=i + 1, prefix=tb_prefix)

            if verbose and ((i + 1) % 5 == 0 or (i + 1) == total):
                print(f"Generated candidate pool for sample [{i+1}/{total}]...")

        return self.compute_metrics_from_pools(pools)

    def evaluate_dual_temperatures(
        self,
        samples: List[Dict[str, Any]],
        max_samples: Optional[int] = None,
        max_new_tokens: int = 256,
        temperatures: Tuple[float, float] = (0.4, 0.8),
        sampling_top_p: float = 0.95,
        use_cache: bool = True,
        verbose: bool = True,
        log_writer: Optional[Any] = None,
        log_interval: int = 10,
        tb_prefix_t1: str = "TTS_T04",
        tb_prefix_t2: str = "TTS_T08",
    ) -> Tuple[TestTimeScalingResult, TestTimeScalingResult]:
        """
        Evaluates test-time scaling across two temperatures (default: T=0.4 and T=0.8) simultaneously.
        Greedy baseline is executed only ONCE per sample to prevent redundant computation.
        Synchronizes random seeds across both temperatures for scientific apples-to-apples comparison.
        """
        if max_samples is not None:
            samples = samples[:max_samples]

        total = len(samples)
        if total == 0:
            return (
                TestTimeScalingResult(total_samples=0, k_values=self.k_values),
                TestTimeScalingResult(total_samples=0, k_values=self.k_values),
            )

        t1, t2 = temperatures
        max_k = max(self.k_values)
        is_cuda = self.engine.device.type == "cuda"

        pools_t1: List[SampleCandidatePool] = []
        pools_t2: List[SampleCandidatePool] = []

        for i, s in enumerate(samples):
            question = s.get("question", "")
            gt_raw = s.get("final_answer", s.get("answer", s.get("ground_truth_answer", "")))
            if "####" in str(gt_raw):
                gt_answer = str(gt_raw).rsplit("####", 1)[-1].strip()
            else:
                gt_answer = str(gt_raw).strip()

            prompt_text = f"<bos>Question:\n{question}\n\nSolution:\n"

            # 1. Greedy candidate (computed once)
            greedy_config = GenerationConfig(
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                temperature=0.0,
                do_sample=False,
                stop_token_ids=self.stop_token_ids,
            )
            if is_cuda:
                torch.cuda.synchronize(self.engine.device)
            t0 = time.perf_counter()
            greedy_gen = self.engine.generate(prompt_text, config=greedy_config)
            if is_cuda:
                torch.cuda.synchronize(self.engine.device)
            greedy_lat = time.perf_counter() - t0

            greedy_text = greedy_gen.generated_text or ""
            if not greedy_text and greedy_gen.generated_ids:
                try:
                    greedy_text = self.tokenizer.decode(greedy_gen.generated_ids)
                except Exception:
                    greedy_text = ""

            greedy_reas_tokens = 0
            greedy_reas_txt = GSM8KAnswerParser.extract_reasoning(greedy_text)
            if greedy_reas_txt:
                greedy_reas_tokens = len(self.tokenizer.encode(greedy_reas_txt, add_bos=False, add_eos=False))

            greedy_cand = CandidateTrace.from_raw_generation(
                candidate_id=-1,
                raw_text=greedy_text,
                prompt=prompt_text,
                seed=None,
                reasoning_tokens=greedy_reas_tokens,
                generated_tokens=len(greedy_gen.generated_ids),
                latency_s=greedy_lat,
            )

            # Helper to generate a candidate pool for a given temperature
            def _generate_pool_for_temp(temp: float) -> List[CandidateTrace]:
                cands: List[CandidateTrace] = []
                for cand_idx in range(max_k):
                    seed = self.candidate_seeds[cand_idx] if cand_idx < len(self.candidate_seeds) else 42 + cand_idx
                    s_config = GenerationConfig(
                        max_new_tokens=max_new_tokens,
                        use_cache=use_cache,
                        temperature=temp,
                        top_p=sampling_top_p,
                        do_sample=True,
                        seed=seed,
                        stop_token_ids=self.stop_token_ids,
                    )
                    if is_cuda:
                        torch.cuda.synchronize(self.engine.device)
                    t_start = time.perf_counter()
                    s_gen = self.engine.generate(prompt_text, config=s_config)
                    if is_cuda:
                        torch.cuda.synchronize(self.engine.device)
                    s_lat = time.perf_counter() - t_start

                    s_text = s_gen.generated_text or ""
                    if not s_text and s_gen.generated_ids:
                        try:
                            s_text = self.tokenizer.decode(s_gen.generated_ids)
                        except Exception:
                            s_text = ""

                    s_reas_tokens = 0
                    s_reas_txt = GSM8KAnswerParser.extract_reasoning(s_text)
                    if s_reas_txt:
                        s_reas_tokens = len(self.tokenizer.encode(s_reas_txt, add_bos=False, add_eos=False))

                    cands.append(
                        CandidateTrace.from_raw_generation(
                            candidate_id=cand_idx,
                            raw_text=s_text,
                            prompt=prompt_text,
                            seed=seed,
                            reasoning_tokens=s_reas_tokens,
                            generated_tokens=len(s_gen.generated_ids),
                            latency_s=s_lat,
                        )
                    )
                return cands

            # 2. Generate T1 and T2 pools
            cands_t1 = _generate_pool_for_temp(t1)
            cands_t2 = _generate_pool_for_temp(t2)

            pools_t1.append(
                SampleCandidatePool(
                    sample_id=i,
                    question=question,
                    ground_truth=gt_answer,
                    greedy_candidate=greedy_cand,
                    candidates=cands_t1,
                )
            )
            pools_t2.append(
                SampleCandidatePool(
                    sample_id=i,
                    question=question,
                    ground_truth=gt_answer,
                    greedy_candidate=greedy_cand,
                    candidates=cands_t2,
                )
            )

            # Live Periodic TensorBoard Logging
            if log_writer is not None and ((i + 1) % log_interval == 0 or (i + 1) == total):
                res_t1_running = self.compute_metrics_from_pools(pools_t1)
                res_t2_running = self.compute_metrics_from_pools(pools_t2)
                res_t1_running.log_to_tensorboard(log_writer, global_step=i + 1, prefix=tb_prefix_t1)
                res_t2_running.log_to_tensorboard(log_writer, global_step=i + 1, prefix=tb_prefix_t2)

            if verbose and ((i + 1) % 5 == 0 or (i + 1) == total):
                print(f"Generated dual-temp pools (T={t1}, T={t2}) for sample [{i+1}/{total}]...")

        return (
            self.compute_metrics_from_pools(pools_t1),
            self.compute_metrics_from_pools(pools_t2),
        )

    def compute_metrics_from_pools(
        self,
        pools: List[SampleCandidatePool],
    ) -> TestTimeScalingResult:
        """
        Computes all scientific metrics from pre-generated candidate pools.
        """
        total = len(pools)
        if total == 0:
            return TestTimeScalingResult(total_samples=0, k_values=self.k_values)

        # 1. Greedy Baseline metrics
        greedy_strict_correct = 0
        greedy_flex_correct = 0
        greedy_fmt_valid = 0
        greedy_tokens_sum = 0
        greedy_lat_sum = 0.0

        for p in pools:
            gc = p.greedy_candidate
            if gc is not None:
                if gc.strict_answer is not None and GSM8KAnswerParser.is_exact_match(
                    gc.strict_answer, p.ground_truth, strict=True
                ):
                    greedy_strict_correct += 1
                if gc.normalized_answer is not None and GSM8KAnswerParser.is_exact_match(
                    gc.normalized_answer, p.ground_truth, strict=False
                ):
                    greedy_flex_correct += 1
                if gc.format_compliance.get("is_valid", False):
                    greedy_fmt_valid += 1
                greedy_tokens_sum += gc.generated_tokens
                greedy_lat_sum += gc.latency_s

        greedy_strict_acc = greedy_strict_correct / total
        greedy_flex_acc = greedy_flex_correct / total
        greedy_fmt_rate = greedy_fmt_valid / total
        greedy_avg_tokens = greedy_tokens_sum / total
        greedy_avg_lat = greedy_lat_sum / total

        # 2. Scaling metrics across K / N
        pass_at_k_map: Dict[int, float] = {}
        voting_strict_acc_map: Dict[int, float] = {}
        voting_flex_acc_map: Dict[int, float] = {}
        bon_format_acc_map: Dict[int, float] = {}
        bon_arith_acc_map: Dict[int, float] = {}
        bon_comb_acc_map: Dict[int, float] = {}
        tokens_by_k_map: Dict[int, float] = {}
        latency_by_k_map: Dict[int, float] = {}

        for k in self.k_values:
            pass_k_hits = 0
            vote_s_hits = 0
            vote_f_hits = 0
            bon_fmt_hits = 0
            bon_arith_hits = 0
            bon_comb_hits = 0
            k_tokens_sum = 0
            k_lat_sum = 0.0

            for p in pools:
                # Pass@k (Observed on fixed candidate pool)
                if p.pass_at_k(k, strict=False):
                    pass_k_hits += 1

                # Majority Voting (Strict & Flexible)
                vote_res_s = p.majority_vote(k, strict=True)
                if vote_res_s.is_correct:
                    vote_s_hits += 1

                vote_res_f = p.majority_vote(k, strict=False)
                if vote_res_f.is_correct:
                    vote_f_hits += 1

                # Best-of-N Reranking
                bon_fmt = p.best_of_n(k, self.format_verifier, strict=False)
                if bon_fmt.is_correct:
                    bon_fmt_hits += 1

                bon_arith = p.best_of_n(k, self.arith_verifier, strict=False)
                if bon_arith.is_correct:
                    bon_arith_hits += 1

                bon_comb = p.best_of_n(k, self.combined_verifier, strict=False)
                if bon_comb.is_correct:
                    bon_comb_hits += 1

                # Cumulative resource cost for generating k candidates
                prefix_cands = p.get_prefix(k)
                k_tokens_sum += sum(c.generated_tokens for c in prefix_cands)
                k_lat_sum += sum(c.latency_s for c in prefix_cands)

            pass_at_k_map[k] = pass_k_hits / total
            voting_strict_acc_map[k] = vote_s_hits / total
            voting_flex_acc_map[k] = vote_f_hits / total
            bon_format_acc_map[k] = bon_fmt_hits / total
            bon_arith_acc_map[k] = bon_arith_hits / total
            bon_comb_acc_map[k] = bon_comb_hits / total
            tokens_by_k_map[k] = k_tokens_sum / total
            latency_by_k_map[k] = k_lat_sum / total

        return TestTimeScalingResult(
            total_samples=total,
            k_values=self.k_values,
            greedy_strict_acc=greedy_strict_acc,
            greedy_flexible_acc=greedy_flex_acc,
            greedy_avg_tokens=greedy_avg_tokens,
            greedy_avg_latency_s=greedy_avg_lat,
            greedy_format_rate=greedy_fmt_rate,
            pass_at_k=pass_at_k_map,
            voting_strict_acc=voting_strict_acc_map,
            voting_flexible_acc=voting_flex_acc_map,
            best_of_n_format_acc=bon_format_acc_map,
            best_of_n_arithmetic_acc=bon_arith_acc_map,
            best_of_n_combined_acc=bon_comb_acc_map,
            avg_tokens_by_k=tokens_by_k_map,
            avg_latency_by_k=latency_by_k_map,
            pools=pools,
        )
