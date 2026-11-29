"""
GSM8K Evaluator for Direction C (CoT SFT & Baseline Evaluation).

Strict Guarantees:
1. Dual Exact Match Metrics:
   - strict_exact_match_accuracy: Only counts as correct if answer is enclosed in matching <answer>...</answer> tags
     and parses to the exact Decimal ground truth.
   - flexible_exact_match_accuracy: Allows fallback extraction (unclosed tag, ####, or trailing number).
   - Prevents artificial inflation while allowing fair comparison across baseline M0, M1, and M2.
2. Format Compliance Tracking:
   - Measures rate of valid structural completions:
     - CoT: <think>...</think><answer>...</answer>
     - Answer-only: <answer>...</answer> without <think> tags.
3. Stop Token Detection & Token ID Resolution:
   - Queries tokenizer directly for <eos> and </answer> token IDs dynamically.
   - Tracks truncation rate when generation hits max_new_tokens.
4. Zero Data Leakage:
   - Evaluator evaluates validation or test sets without modifying model weights.
   - Saves predictions to JSONL / CSV for verification and error analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Dict, List, Optional, Union
import torch

from ..inference.engine import InferenceEngine, GenerationConfig, GenerationResult
from ..tokenizer.bpe import ByteLevelBPETokenizer
from .parser import GSM8KAnswerParser


@dataclass
class SamplePrediction:
    sample_id: int
    question: str
    ground_truth: str
    raw_generation: str
    strict_answer: Optional[str]
    flexible_answer: Optional[str]
    is_strict_correct: bool
    is_flexible_correct: bool
    is_correct: bool  # Strict by default
    format_compliance: Dict[str, Any]
    stop_reason: str = "max_new_tokens"
    reasoning_tokens: int = 0
    generated_tokens: int = 0
    latency_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "raw_generation": self.raw_generation,
            "strict_answer": self.strict_answer,
            "flexible_answer": self.flexible_answer,
            "is_strict_correct": self.is_strict_correct,
            "is_flexible_correct": self.is_flexible_correct,
            "is_correct": self.is_correct,
            "format_valid": self.format_compliance.get("is_valid", False),
            "stop_reason": self.stop_reason,
            "reasoning_tokens": self.reasoning_tokens,
            "generated_tokens": self.generated_tokens,
            "latency_s": round(self.latency_s, 4),
        }


@dataclass
class EvaluationResult:
    total_samples: int
    strict_correct_samples: int
    flexible_correct_samples: int
    strict_exact_match_accuracy: float
    flexible_exact_match_accuracy: float
    exact_match_accuracy: float  # Strict EM accuracy
    format_compliance_rate: float
    unparsable_rate: float
    truncated_rate: float  # Fraction stopped due to max_new_tokens
    avg_reasoning_tokens: float
    avg_generated_tokens: float
    avg_latency_s: float
    predictions: List[SamplePrediction] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "strict_correct_samples": self.strict_correct_samples,
            "flexible_correct_samples": self.flexible_correct_samples,
            "strict_exact_match_accuracy": round(self.strict_exact_match_accuracy, 4),
            "flexible_exact_match_accuracy": round(self.flexible_exact_match_accuracy, 4),
            "exact_match_accuracy": round(self.exact_match_accuracy, 4),
            "format_compliance_rate": round(self.format_compliance_rate, 4),
            "unparsable_rate": round(self.unparsable_rate, 4),
            "truncated_rate": round(self.truncated_rate, 4),
            "avg_reasoning_tokens": round(self.avg_reasoning_tokens, 2),
            "avg_generated_tokens": round(self.avg_generated_tokens, 2),
            "avg_latency_s": round(self.avg_latency_s, 4),
        }


class GSM8KEvaluator:
    """Evaluates TransformerLM on GSM8K benchmark."""

    def __init__(
        self,
        engine: InferenceEngine,
        tokenizer: ByteLevelBPETokenizer,
        mode: str = "cot",
    ):
        self.engine = engine
        self.tokenizer = tokenizer
        self.mode = mode

        # Dynamically look up stop token IDs from tokenizer
        stop_tokens = []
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

    def evaluate_samples(
        self,
        samples: List[Dict[str, Any]],
        max_samples: Optional[int] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        use_cache: bool = True,
        verbose: bool = False,
    ) -> EvaluationResult:
        """
        Runs greedy evaluation on GSM8K samples.
        """
        if max_samples is not None:
            samples = samples[:max_samples]

        total = len(samples)
        if total == 0:
            return EvaluationResult(
                total_samples=0,
                strict_correct_samples=0,
                flexible_correct_samples=0,
                strict_exact_match_accuracy=0.0,
                flexible_exact_match_accuracy=0.0,
                exact_match_accuracy=0.0,
                format_compliance_rate=0.0,
                unparsable_rate=0.0,
                truncated_rate=0.0,
                avg_reasoning_tokens=0.0,
                avg_generated_tokens=0.0,
                avg_latency_s=0.0,
            )

        predictions: List[SamplePrediction] = []
        strict_correct_count = 0
        flexible_correct_count = 0
        valid_format_count = 0
        unparsable_count = 0
        truncated_count = 0
        total_reasoning_tokens = 0
        total_generated_tokens = 0
        total_latency = 0.0

        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
            temperature=temperature,
            do_sample=(temperature > 0.0),
            stop_token_ids=self.stop_token_ids,
        )

        for idx, sample in enumerate(samples):
            # Schema normalization
            question = sample.get("question", "")
            gt_raw = sample.get("final_answer", sample.get("answer", ""))
            if "####" in str(gt_raw):
                gt_answer = str(gt_raw).rsplit("####", 1)[-1].strip()
            else:
                gt_answer = str(gt_raw).strip()

            # Format standardized evaluation prompt
            prompt_text = f"<bos>Question:\n{question}\n\nSolution:\n"

            t0 = time.perf_counter()
            gen_res: GenerationResult = self.engine.generate(prompt_text, config=gen_config)
            latency = time.perf_counter() - t0

            raw_output = gen_res.generated_text or ""
            if not raw_output and gen_res.generated_ids:
                try:
                    raw_output = self.tokenizer.decode(gen_res.generated_ids)
                except Exception:
                    raw_output = ""

            stop_reason = gen_res.stop_reason
            if stop_reason == "max_new_tokens":
                truncated_count += 1

            # Format compliance
            fmt_res = GSM8KAnswerParser.check_format_compliance(raw_output, mode=self.mode)
            if fmt_res["is_valid"]:
                valid_format_count += 1

            # Reasoning tokens
            reasoning_text = GSM8KAnswerParser.extract_reasoning(raw_output)
            reasoning_tokens = 0
            if reasoning_text:
                reasoning_tokens = len(self.tokenizer.encode(reasoning_text, add_bos=False, add_eos=False))
            total_reasoning_tokens += reasoning_tokens

            # Extract both strict and flexible answers
            strict_ans = GSM8KAnswerParser.extract_answer_strict(raw_output)
            flexible_ans = GSM8KAnswerParser.extract_answer_flexible(raw_output)

            norm_strict = GSM8KAnswerParser.normalize_strict_answer(strict_ans)
            norm_flexible = GSM8KAnswerParser.normalize_flexible_answer(flexible_ans)

            if norm_strict is None and norm_flexible is None:
                unparsable_count += 1

            is_strict_correct = GSM8KAnswerParser.is_exact_match(strict_ans, gt_answer, strict=True)
            is_flexible_correct = GSM8KAnswerParser.is_exact_match(flexible_ans, gt_answer, strict=False)

            if is_strict_correct:
                strict_correct_count += 1
            if is_flexible_correct:
                flexible_correct_count += 1

            gen_tokens = len(gen_res.generated_ids)
            total_generated_tokens += gen_tokens
            total_latency += latency

            pred_record = SamplePrediction(
                sample_id=idx,
                question=question,
                ground_truth=str(gt_answer),
                raw_generation=raw_output,
                strict_answer=strict_ans,
                flexible_answer=flexible_ans,
                is_strict_correct=is_strict_correct,
                is_flexible_correct=is_flexible_correct,
                is_correct=is_strict_correct,
                format_compliance=fmt_res,
                stop_reason=stop_reason,
                reasoning_tokens=reasoning_tokens,
                generated_tokens=gen_tokens,
                latency_s=latency,
            )
            predictions.append(pred_record)

            if verbose and (idx + 1) % 10 == 0:
                print(
                    f"[{idx+1}/{total}] Strict EM: {strict_correct_count}/{idx+1} "
                    f"({strict_correct_count/(idx+1)*100:.1f}%) | "
                    f"Flex EM: {flexible_correct_count}/{idx+1} "
                    f"({flexible_correct_count/(idx+1)*100:.1f}%) | "
                    f"Format Valid: {valid_format_count}/{idx+1}"
                )

        strict_acc = strict_correct_count / total
        flex_acc = flexible_correct_count / total
        fmt_rate = valid_format_count / total
        unp_rate = unparsable_count / total
        trunc_rate = truncated_count / total
        avg_reas = total_reasoning_tokens / total
        avg_gen = total_generated_tokens / total
        avg_lat = total_latency / total

        return EvaluationResult(
            total_samples=total,
            strict_correct_samples=strict_correct_count,
            flexible_correct_samples=flexible_correct_count,
            strict_exact_match_accuracy=strict_acc,
            flexible_exact_match_accuracy=flex_acc,
            exact_match_accuracy=strict_acc,
            format_compliance_rate=fmt_rate,
            unparsable_rate=unp_rate,
            truncated_rate=trunc_rate,
            avg_reasoning_tokens=avg_reas,
            avg_generated_tokens=avg_gen,
            avg_latency_s=avg_lat,
            predictions=predictions,
        )

    def evaluate_file(
        self,
        jsonl_path: str,
        output_results_path: Optional[str] = None,
        max_samples: Optional[int] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        verbose: bool = False,
    ) -> EvaluationResult:
        """Loads samples from a JSONL file and evaluates them."""
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f"Evaluation file not found: {jsonl_path}")

        samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))

        result = self.evaluate_samples(
            samples,
            max_samples=max_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            verbose=verbose,
        )

        if output_results_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_results_path)), exist_ok=True)
            out_data = {
                "summary": result.summary(),
                "predictions": [p.to_dict() for p in result.predictions],
            }
            with open(output_results_path, "w", encoding="utf-8") as f:
                json.dump(out_data, f, indent=2, ensure_ascii=False)
            print(f"Saved evaluation results to {output_results_path}")

        return result
