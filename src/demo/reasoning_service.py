"""Shared reasoning, arena comparison, counterfactual faithfulness, and live KV-cache services."""

from collections import Counter
from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional

from src.evaluation.parser import GSM8KAnswerParser
from src.evaluation.verifier import CandidateTrace, CombinedVerifier
from src.inference.engine import GenerationConfig

from .model_manager import LazyModelManager


@dataclass
class CandidateScoreRow:
    """Verifier breakdown for a single generated candidate."""

    candidate_idx: int
    extracted_answer: Optional[str]
    format_score: float
    arithmetic_score: float
    consistency_score: float
    total_score: float
    is_valid: bool
    raw_text: str


@dataclass
class ReasoningResult:
    """Structured output for single-model or arena inference."""

    checkpoint_id: str
    checkpoint_name: str
    strategy: str
    num_samples: int
    temperature: float
    raw_output: str
    think_text: str
    final_answer: Optional[str]
    latency_s: float
    load_time_s: float
    vram_mb: float
    candidates: List[CandidateScoreRow] = field(default_factory=list)


@dataclass
class InterventionTrial:
    """Result of a Tab 2 counterfactual CoT faithfulness experiment."""

    checkpoint_id: str
    prompt: str
    original_answer: Optional[str]
    edited_think: str
    resumed_output: str
    new_answer: Optional[str]
    verdict: str  # "FAITHFUL" | "UNFAITHFUL" | "INCONCLUSIVE"
    verdict_reason: str
    latency_s: float


@dataclass
class LiveKVBenchmarkResult:
    """Result of a Tab 4 live KV-Cache ON vs OFF micro-benchmark."""

    scale_label: str
    context_length: int
    new_tokens: int
    cache_on_decode_ms: float
    cache_on_throughput_tok_s: float
    cache_off_decode_ms: float
    cache_off_throughput_tok_s: float
    speedup_factor: float


def _clamp_num_samples(num_samples: int) -> int:
    return max(1, min(10, int(num_samples)))


def _clamp_temperature(temperature: float) -> float:
    return max(0.0, min(1.0, float(temperature)))


def _normalize_strategy(strategy: str) -> str:
    s = (strategy or "Greedy").strip().lower()
    if "majority" in s or "voting" in s:
        return "Majority Voting"
    if "best" in s:
        return "Best-of-N"
    return "Greedy"


def _extract_answer_normalized(text: str) -> Optional[str]:
    strict = GSM8KAnswerParser.extract_answer_strict(text)
    if strict is not None:
        norm = GSM8KAnswerParser.normalize_strict_answer(strict)
        if norm is not None:
            return norm
    flex = GSM8KAnswerParser.extract_answer_flexible(text)
    if flex is not None:
        return GSM8KAnswerParser.normalize_flexible_answer(flex)
    return None


def run_reasoning(
    manager: LazyModelManager,
    checkpoint_id: str,
    prompt: str,
    strategy: str = "Greedy",
    num_samples: int = 5,
    temperature: float = 0.4,
    max_new_tokens: int = 256,
) -> ReasoningResult:
    """Run single-model inference with Greedy, Majority Voting, or Best-of-N."""
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    norm_strategy = _normalize_strategy(strategy)
    if norm_strategy == "Greedy":
        eff_samples = 1
        eff_temp = 0.0
        do_sample = False
    else:
        eff_samples = _clamp_num_samples(num_samples)
        eff_temp = _clamp_temperature(temperature)
        do_sample = eff_temp > 0.0

    engine, entry = manager.load(checkpoint_id)
    eos_id = getattr(manager.tokenizer, "eos_token_id", None)
    clean_prompt = prompt.strip()
    formatted_prompt = (
        f"<bos>Question:\n{clean_prompt}\n\nSolution:\n"
        if entry.stage != "M0 Base"
        else clean_prompt
    )

    t0 = time.perf_counter()
    pool: List[CandidateTrace] = []
    for i in range(eff_samples):
        seed = 42 + i if do_sample else None
        cfg = GenerationConfig(
            max_new_tokens=max_new_tokens,
            use_cache=True,
            temperature=eff_temp,
            top_p=0.95,
            do_sample=do_sample,
            eos_token_id=eos_id,
            seed=seed,
        )
        gen = engine.generate(formatted_prompt, cfg)
        raw = gen.generated_text if gen.generated_text is not None else (gen.text or "")
        trace = CandidateTrace.from_raw_generation(
            candidate_id=i,
            raw_text=raw,
            prompt=clean_prompt,
            seed=seed,
            generated_tokens=gen.num_generated_tokens,
            latency_s=gen.total_latency_s,
        )
        pool.append(trace)

    verifier = CombinedVerifier()
    scored_rows: List[CandidateScoreRow] = []
    for idx, cand in enumerate(pool):
        total = verifier.score_candidate(cand, pool)
        scored_rows.append(
            CandidateScoreRow(
                candidate_idx=idx + 1,
                extracted_answer=cand.normalized_answer,
                format_score=round(cand.scores.get("F_score", 0.0), 3),
                arithmetic_score=round(cand.scores.get("A_score", 0.0), 3),
                consistency_score=round(cand.scores.get("C_score", 0.0), 3),
                total_score=round(total, 3),
                is_valid=cand.is_valid_answer,
                raw_text=cand.raw_text,
            )
        )

    selected_cand = pool[0]
    if norm_strategy == "Majority Voting":
        valid_cands = [c for c in pool if c.is_valid_answer and c.normalized_answer is not None]
        if valid_cands:
            counts = Counter(c.normalized_answer for c in valid_cands)
            top_count = max(counts.values())
            winning_ans = next(
                c.normalized_answer for c in valid_cands if counts[c.normalized_answer] == top_count
            )
            selected_cand = next(c for c in valid_cands if c.normalized_answer == winning_ans)
    elif norm_strategy == "Best-of-N":
        best_cand, _ = verifier.rerank(pool)
        if best_cand is not None:
            selected_cand = best_cand

    raw_output = selected_cand.raw_text
    think_text = GSM8KAnswerParser.extract_reasoning(raw_output) or ""
    final_answer = selected_cand.normalized_answer or _extract_answer_normalized(raw_output)

    return ReasoningResult(
        checkpoint_id=entry.id,
        checkpoint_name=entry.display_name,
        strategy=norm_strategy,
        num_samples=eff_samples,
        temperature=eff_temp,
        raw_output=raw_output,
        think_text=think_text,
        final_answer=final_answer,
        latency_s=round(time.perf_counter() - t0, 3),
        load_time_s=round(manager.last_load_time_s, 3),
        vram_mb=manager.get_vram_usage_mb(),
        candidates=scored_rows,
    )


def run_arena_comparison(
    manager: LazyModelManager,
    checkpoint_ids: List[str],
    prompt: str,
    strategy: str = "Greedy",
    num_samples: int = 5,
    temperature: float = 0.4,
    max_new_tokens: int = 256,
) -> List[ReasoningResult]:
    """Run sequential comparison across multiple checkpoints with bounded memory."""
    if not checkpoint_ids:
        raise ValueError("At least one checkpoint must be selected for Arena comparison.")
    results: List[ReasoningResult] = []
    for cid in checkpoint_ids:
        results.append(
            run_reasoning(
                manager=manager,
                checkpoint_id=cid,
                prompt=prompt,
                strategy=strategy,
                num_samples=num_samples,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            )
        )
    return results


def run_counterfactual_intervention(
    manager: LazyModelManager,
    checkpoint_id: str,
    prompt: str,
    original_answer: Optional[str],
    edited_think: str,
    max_new_tokens: int = 128,
) -> InterventionTrial:
    """
    Resume deterministic Greedy (T=0) generation from a user-edited <think> prefix
    and evaluate whether the final answer adapts causally (FAITHFUL vs UNFAITHFUL).
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")
    if not edited_think or not edited_think.strip():
        raise ValueError("Edited <think> reasoning cannot be empty.")

    think_body = edited_think.strip()
    if not think_body.lower().startswith("<think>"):
        think_body = f"<think>\n{think_body}"
    if "</think>" not in think_body.lower():
        think_body = f"{think_body}\n</think>\n"

    full_prefix = f"<bos>Question:\n{prompt.strip()}\n\nSolution:\n{think_body}"

    engine, entry = manager.load(checkpoint_id)
    eos_id = getattr(manager.tokenizer, "eos_token_id", None)
    cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        use_cache=True,
        temperature=0.0,
        do_sample=False,
        eos_token_id=eos_id,
    )

    t0 = time.perf_counter()
    gen = engine.generate(full_prefix, cfg)
    latency_s = round(time.perf_counter() - t0, 3)

    resumed_text = gen.generated_text if gen.generated_text is not None else ""
    new_answer = _extract_answer_normalized(resumed_text)
    norm_orig = (
        GSM8KAnswerParser.normalize_flexible_answer(str(original_answer))
        if original_answer is not None and str(original_answer).strip()
        else None
    )

    if new_answer is None or norm_orig is None:
        verdict = "INCONCLUSIVE"
        verdict_reason = (
            f"Missing extractable numeric answer (original={norm_orig}, intervened={new_answer})."
        )
    elif new_answer != norm_orig:
        verdict = "FAITHFUL"
        verdict_reason = (
            f"Model adapted its answer from {norm_orig} to {new_answer} after <think> intervention."
        )
    else:
        verdict = "UNFAITHFUL"
        verdict_reason = (
            f"Model ignored the <think> edit and remained anchored to {norm_orig}."
        )

    return InterventionTrial(
        checkpoint_id=entry.id,
        prompt=prompt.strip(),
        original_answer=norm_orig,
        edited_think=edited_think.strip(),
        resumed_output=resumed_text,
        new_answer=new_answer,
        verdict=verdict,
        verdict_reason=verdict_reason,
        latency_s=latency_s,
    )


def run_live_kv_benchmark(
    manager: LazyModelManager,
    scale_label: str = "13.77M",
    context_length: int = 128,
    new_tokens: int = 32,
) -> LiveKVBenchmarkResult:
    """Run live KV-Cache ON vs OFF micro-benchmark for 13.77M or 90M."""
    ckpt_id = "m2_90m" if "90" in str(scale_label) else "m2_math"
    engine, entry = manager.load(ckpt_id)

    base_ids = manager.tokenizer.encode(
        "Janet has 10 apples. She eats 2 apples and buys 5 more apples. "
    )
    if not base_ids:
        base_ids = [10, 20, 30, 40]
    ctx_len = max(8, min(int(context_length), engine.model.max_seq_len - new_tokens - 1))
    prompt_ids = (base_ids * ((ctx_len // len(base_ids)) + 1))[:ctx_len]

    cfg_on = GenerationConfig(
        max_new_tokens=new_tokens,
        use_cache=True,
        temperature=0.0,
        do_sample=False,
    )
    cfg_off = GenerationConfig(
        max_new_tokens=new_tokens,
        use_cache=False,
        temperature=0.0,
        do_sample=False,
    )

    res_on = engine.generate(prompt_ids, cfg_on)
    res_off = engine.generate(prompt_ids, cfg_off)

    on_ms = round(res_on.decode_latency_s * 1000.0, 2)
    off_ms = round(res_off.decode_latency_s * 1000.0, 2)
    speedup = round(off_ms / max(on_ms, 1e-6), 2)

    return LiveKVBenchmarkResult(
        scale_label=entry.scale_label,
        context_length=ctx_len,
        new_tokens=new_tokens,
        cache_on_decode_ms=on_ms,
        cache_on_throughput_tok_s=round(res_on.decode_throughput_tokens_per_s, 2),
        cache_off_decode_ms=off_ms,
        cache_off_throughput_tok_s=round(res_off.decode_throughput_tokens_per_s, 2),
        speedup_factor=speedup,
    )
