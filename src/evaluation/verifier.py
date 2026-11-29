"""
Verifier and Reranker System for Best-of-N Test-Time Compute (Direction C).

Strict Scientific Standards:
1. Zero Data Leakage:
   - Verifiers NEVER have access to ground truth answers during scoring or ranking.
   - All verifier parameters and scoring weights are either unsupervised or tuned
     strictly on validation splits, never on test data (§1.4.6).
2. Safe AST-Based Arithmetic Parsing with Complexity Limits:
   - Evaluates arithmetic expressions in reasoning traces without ever invoking unsafe eval().
   - Whitelists purely mathematical AST nodes: Add, Sub, Mult, Div, FloorDiv, Mod, Pow, USub, UAdd.
   - Strictly enforces complexity limits: max node count (50), max AST depth (10), operand magnitude bounds.
   - Rejects function calls, attribute access, and arbitrary code execution.
3. Multi-Tier Verifier Suite:
   - Version 1 (FormatVerifier): Validates structural tags (<think>...</think><answer>...</answer>).
   - Version 2 (ArithmeticVerifier): Validates correctness of arithmetic calculations in reasoning steps.
   - Version 3 (CombinedVerifier): S(y) = w_f * F(y) + w_a * A(y) + w_c * C(y), combining format,
     arithmetic soundness, and ensemble agreement/consistency.
4. Deterministic Tie-Breaking & Invalid Candidate Filtering:
   - Invalid candidates (unparsable or missing answer) are strictly filtered out before ranking
     so they NEVER win over valid candidates (§1.4.6).
   - Retains original candidate pool indices to enforce deterministic first-seen tie-breaking.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import math
import operator
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .parser import GSM8KAnswerParser


# Safe binary and unary operations for mathematical AST parsing
_SAFE_OPERATORS: Dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# AST complexity limits to protect against DoS or pathological expressions
MAX_AST_NODES = 50
MAX_AST_DEPTH = 10
MAX_EXPONENT = 50
MAX_OPERAND_MAGNITUDE = 1e12


def safe_eval_arithmetic_expr(expr_str: str) -> Optional[float]:
    """
    Safely evaluate a mathematical expression string using Python's AST parser with complexity bounds.
    Never executes arbitrary code or function calls.

    Supports: +, -, *, /, //, %, **, parentheses, and integers/floats.
    Returns None if expression is invalid, contains unsafe syntax, exceeds complexity limits,
    or causes ZeroDivisionError.
    """
    cleaned = expr_str.strip()
    if not cleaned:
        return None

    # Replace unicode multiplication/division symbols
    cleaned = cleaned.replace("×", "*").replace("÷", "/").replace("^", "**")
    # Remove thousand commas inside numbers: e.g., 1,000 -> 1000
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)

    try:
        node = ast.parse(cleaned, mode="eval")
    except (SyntaxError, MemoryError, ValueError):
        return None

    # Complexity Guard 1: Limit total AST nodes
    node_count = sum(1 for _ in ast.walk(node))
    if node_count > MAX_AST_NODES:
        return None

    def _eval_node(n: ast.AST, depth: int = 0) -> float:
        # Complexity Guard 2: Limit AST recursion depth
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"AST depth limit {MAX_AST_DEPTH} exceeded")

        if isinstance(n, ast.Expression):
            return _eval_node(n.body, depth + 1)
        elif isinstance(n, ast.Constant):
            if isinstance(n.value, (int, float)):
                val = float(n.value)
                if abs(val) > MAX_OPERAND_MAGNITUDE:
                    raise ValueError("Operand magnitude too large")
                return val
            return float("nan")
        elif isinstance(n, ast.BinOp):
            op_type = type(n.op)
            if op_type not in _SAFE_OPERATORS:
                raise ValueError(f"Unsupported binary operator: {op_type}")
            left_val = _eval_node(n.left, depth + 1)
            right_val = _eval_node(n.right, depth + 1)
            if math.isnan(left_val) or math.isnan(right_val):
                return float("nan")
            if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right_val == 0:
                raise ZeroDivisionError("Division by zero")
            if op_type == ast.Pow:
                if abs(right_val) > MAX_EXPONENT or abs(left_val) > 1e6:
                    raise ValueError("Exponent or base too large")
            return float(_SAFE_OPERATORS[op_type](left_val, right_val))
        elif isinstance(n, ast.UnaryOp):
            op_type = type(n.op)
            if op_type not in _SAFE_OPERATORS:
                raise ValueError(f"Unsupported unary operator: {op_type}")
            operand_val = _eval_node(n.operand, depth + 1)
            if math.isnan(operand_val):
                return float("nan")
            return float(_SAFE_OPERATORS[op_type](operand_val))
        else:
            raise ValueError(f"Unsupported AST node: {type(n)}")

    try:
        val = _eval_node(node, depth=0)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    except Exception:
        return None


@dataclass
class CandidateTrace:
    """Represents a single generated reasoning candidate for a question."""
    candidate_id: int
    raw_text: str
    prompt: str = ""
    seed: Optional[int] = None
    strict_answer: Optional[str] = None
    flexible_answer: Optional[str] = None
    is_valid_answer: bool = False
    normalized_answer: Optional[str] = None
    format_compliance: Dict[str, Any] = field(default_factory=dict)
    reasoning_tokens: int = 0
    generated_tokens: int = 0
    latency_s: float = 0.0
    scores: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_raw_generation(
        cls,
        candidate_id: int,
        raw_text: str,
        prompt: str = "",
        seed: Optional[int] = None,
        reasoning_tokens: int = 0,
        generated_tokens: int = 0,
        latency_s: float = 0.0,
    ) -> CandidateTrace:
        """Constructs and normalizes a CandidateTrace from model text output."""
        fmt = GSM8KAnswerParser.check_format_compliance(raw_text, mode="cot")
        strict_ans = GSM8KAnswerParser.extract_answer_strict(raw_text)
        flex_ans = GSM8KAnswerParser.extract_answer_flexible(raw_text)

        norm_strict = GSM8KAnswerParser.normalize_strict_answer(strict_ans)
        norm_flex = GSM8KAnswerParser.normalize_flexible_answer(flex_ans)

        # Canonical final answer: prefer strict if valid Decimal; otherwise flexible fallback
        if norm_strict is not None:
            final_ans = norm_strict
            is_valid = True
        elif norm_flex is not None:
            final_ans = norm_flex
            is_valid = True
        else:
            final_ans = None
            is_valid = False

        return cls(
            candidate_id=candidate_id,
            raw_text=raw_text,
            prompt=prompt,
            seed=seed,
            strict_answer=strict_ans,
            flexible_answer=flex_ans,
            is_valid_answer=is_valid,
            normalized_answer=final_ans,
            format_compliance=fmt,
            reasoning_tokens=reasoning_tokens,
            generated_tokens=generated_tokens,
            latency_s=latency_s,
        )


class BaseVerifier(ABC):
    """Abstract base class for all test-time verifiers and rerankers."""

    @abstractmethod
    def score_candidate(
        self,
        candidate: CandidateTrace,
        pool: Sequence[CandidateTrace],
    ) -> float:
        """
        Computes a non-negative scalar score for a candidate given its pool.
        Higher score represents higher confidence / quality.
        Verifier MUST NOT access test ground truth.
        """
        pass

    def score_pool(
        self,
        pool: Sequence[CandidateTrace],
    ) -> List[float]:
        """Scores each candidate in the given pool."""
        return [self.score_candidate(c, pool) for c in pool]

    def rerank(
        self,
        pool: Sequence[CandidateTrace],
    ) -> Tuple[Optional[CandidateTrace], List[Tuple[CandidateTrace, float]]]:
        """
        Reranks candidates by score in descending order.
        Strict Guarantee: Invalid candidates are filtered out first so they NEVER win (§1.4.6).
        Deterministic tie-breaking: first-seen candidate according to the original pool order.

        Returns:
            (selected_candidate, list_of_(candidate, score))
        """
        if not pool:
            return None, []

        # 1. Strict filtering: Only candidates with a valid parseable answer can be selected
        valid_entries: List[Tuple[int, CandidateTrace]] = [
            (orig_idx, cand)
            for orig_idx, cand in enumerate(pool)
            if cand.is_valid_answer and cand.normalized_answer is not None
        ]

        if not valid_entries:
            # All candidates are unparsable or invalid
            return None, []

        # 2. Score valid candidates. We pass the full original pool so that
        # pool-wide verifiers (like ConsistencyVerifier) measure agreement across all N candidates.
        scored: List[Tuple[int, CandidateTrace, float]] = []
        for orig_idx, cand in valid_entries:
            s = self.score_candidate(cand, pool)
            cand.scores[self.__class__.__name__] = s
            scored.append((orig_idx, cand, s))

        # 3. Sort: primary by score descending (-item[2]), secondary by original index ascending (item[0])
        # This achieves deterministic first-seen tie-breaking
        scored.sort(key=lambda item: (-item[2], item[0]))

        ranked = [(item[1], item[2]) for item in scored]
        best_cand = ranked[0][0] if ranked else None
        return best_cand, ranked


class FormatVerifier(BaseVerifier):
    """
    Version 1: Format Validity Verifier.
    Scores candidates based on compliance with CoT structure:
    - Proper <think>...</think> tags containing non-empty reasoning.
    - Proper <answer>...</answer> tags containing a non-empty answer.
    - Valid numeric Decimal parseability.
    """

    def score_candidate(
        self,
        candidate: CandidateTrace,
        pool: Sequence[CandidateTrace],
    ) -> float:
        fmt = candidate.format_compliance
        if not fmt:
            fmt = GSM8KAnswerParser.check_format_compliance(candidate.raw_text, mode="cot")

        score = 0.0

        # Strict full compliance gets highest base score
        if fmt.get("is_valid", False):
            score += 0.6
        elif fmt.get("has_think_tags", False) and fmt.get("has_answer_tags", False):
            score += 0.4
        elif fmt.get("has_answer_tags", False):
            score += 0.2

        # Non-empty reasoning bonus
        if fmt.get("has_think_tags", False):
            score += 0.1

        # Valid Decimal parseability bonus
        if candidate.is_valid_answer:
            score += 0.2
        if candidate.strict_answer is not None and GSM8KAnswerParser.normalize_strict_answer(candidate.strict_answer):
            score += 0.1

        return min(max(score, 0.0), 1.0)


class ArithmeticVerifier(BaseVerifier):
    """
    Version 2: Rule-Based Arithmetic Consistency Verifier.
    Extracts mathematical expressions from reasoning traces (both GSM8K <<...>> annotations
    and natural language equations) and safely verifies whether LHS == RHS using AST.
    """

    # Regex to capture GSM8K calculation annotations << expression = result >>
    _ANNOTATION_EQ_REGEX = re.compile(r"<<([^<>=]+)=([^<>=]+)>>")
    # Line-level regex for text arithmetic: matches LHS = RHS within a single line (no newline crossing)
    # LHS must start with optional ( or -, followed by numbers/operators/parentheses, and contain at least one math operator
    _LINE_EQ_REGEX = re.compile(
        r"(?<![\w\.\,\+\-\*\/\×\÷\^])"
        r"([\(]?-?\s*\d[\d\.\,\(\)\+\-\*\/\×\÷\^ \t]*?)"
        r"\s*=\s*"
        r"(-?\s*[\d\.\,]+)"
    )

    def extract_equations(self, text: str) -> List[Tuple[str, str]]:
        """
        Extracts candidate equation pairs (lhs_str, rhs_str) from reasoning text.
        Supports:
        - Annotations: <<12+15=27>>
        - Plain text: 2 + 3 = 5, 2 × 3 = 6, 1,000 + 2 = 1002, -2 + 3 = 1, (2 + 3) * 4 = 20, 2^3 = 8
        - Multi-line text: parses line-by-line without crossing newlines
        - Deduplication: merges duplicate annotations and text equations while preserving order
        """
        equations: List[Tuple[str, str]] = []

        # 1. Extract <<lhs=rhs>> calculation annotations
        for match in self._ANNOTATION_EQ_REGEX.finditer(text):
            lhs, rhs = match.group(1).strip(), match.group(2).strip()
            if lhs and rhs:
                equations.append((lhs, rhs))

        # 2. Extract plain text equations line-by-line (removes XML tags first)
        clean_text = re.sub(r"<[^>]+>", " ", text)
        for line in clean_text.splitlines():
            line = line.strip()
            if not line:
                continue
            for match in self._LINE_EQ_REGEX.finditer(line):
                lhs = match.group(1).strip()
                rhs = match.group(2).strip()
                # Ensure LHS actually contains arithmetic operators (not an assignment like x = 5)
                if any(op in lhs for op in ("+", "-", "*", "/", "×", "÷", "^")):
                    equations.append((lhs, rhs))

        # 3. Deduplicate while preserving order (normalizing whitespace)
        seen = set()
        deduped: List[Tuple[str, str]] = []
        for lhs, rhs in equations:
            norm_key = (re.sub(r"\s+", "", lhs), re.sub(r"\s+", "", rhs))
            if norm_key not in seen:
                seen.add(norm_key)
                deduped.append((lhs, rhs))

        return deduped

    def verify_equation(self, lhs_str: str, rhs_str: str, tol: float = 1e-4) -> Optional[bool]:
        """
        Verifies if lhs_str evaluates to rhs_str within numerical tolerance.
        Returns None if parsing fails.
        """
        computed_lhs = safe_eval_arithmetic_expr(lhs_str)
        if computed_lhs is None:
            return None

        clean_rhs = rhs_str.replace(",", "").strip()
        computed_rhs = safe_eval_arithmetic_expr(clean_rhs)
        if computed_rhs is None:
            return None

        return abs(computed_lhs - computed_rhs) <= tol

    def score_candidate(
        self,
        candidate: CandidateTrace,
        pool: Sequence[CandidateTrace],
    ) -> float:
        equations = self.extract_equations(candidate.raw_text)

        if not equations:
            # If no arithmetic expressions detected, return a neutral score if answer is valid
            return 0.5 if candidate.is_valid_answer else 0.0

        correct_count = 0
        verifiable_count = 0

        for lhs, rhs in equations:
            res = self.verify_equation(lhs, rhs)
            if res is not None:
                verifiable_count += 1
                if res is True:
                    correct_count += 1

        if verifiable_count == 0:
            return 0.5 if candidate.is_valid_answer else 0.0

        acc = correct_count / verifiable_count

        # Heavy penalty if candidate makes blatant arithmetic errors
        base_score = acc * 0.8

        # Small bonus if answer is extractable
        if candidate.is_valid_answer:
            base_score += 0.2

        return min(max(base_score, 0.0), 1.0)


class ConsistencyVerifier(BaseVerifier):
    """
    Candidate Agreement / Self-Consistency Verifier.
    Measures the fraction of candidates in the pool whose extracted numerical answer
    matches this candidate's answer:
        C(y) = count(cand_i.normalized_answer == y.normalized_answer) / len(pool)
    """

    def score_candidate(
        self,
        candidate: CandidateTrace,
        pool: Sequence[CandidateTrace],
    ) -> float:
        if not candidate.is_valid_answer or candidate.normalized_answer is None:
            return 0.0

        total_pool_size = len(pool)
        if total_pool_size == 0:
            return 0.0

        target_ans = candidate.normalized_answer
        agree_count = sum(
            1 for c in pool
            if c.is_valid_answer and c.normalized_answer == target_ans
        )

        return agree_count / total_pool_size


class CombinedVerifier(BaseVerifier):
    """
    Version 3: Combined Format, Arithmetic & Consistency Verifier (§1.4.6).
    S(y) = w_format * F(y) + w_arith * A(y) + w_consist * C(y)

    Weights are non-negative and sum to 1.0.
    Tuned strictly on validation sets, never on test data.
    """

    def __init__(
        self,
        w_format: float = 0.2,
        w_arith: float = 0.4,
        w_consist: float = 0.4,
    ):
        for name, w in [("w_format", w_format), ("w_arith", w_arith), ("w_consist", w_consist)]:
            if not math.isfinite(w) or w < 0:
                raise ValueError(f"Weight {name} must be a non-negative finite number, got {w}")

        total = w_format + w_arith + w_consist
        if total <= 0:
            raise ValueError("Total weights must be strictly positive")

        self.w_format = w_format / total
        self.w_arith = w_arith / total
        self.w_consist = w_consist / total

        self.format_verifier = FormatVerifier()
        self.arith_verifier = ArithmeticVerifier()
        self.consist_verifier = ConsistencyVerifier()

    def score_candidate(
        self,
        candidate: CandidateTrace,
        pool: Sequence[CandidateTrace],
    ) -> float:
        # Invalid answers cannot win over valid answers
        if not candidate.is_valid_answer:
            return -1.0

        f_score = self.format_verifier.score_candidate(candidate, pool)
        a_score = self.arith_verifier.score_candidate(candidate, pool)
        c_score = self.consist_verifier.score_candidate(candidate, pool)

        candidate.scores["F_score"] = f_score
        candidate.scores["A_score"] = a_score
        candidate.scores["C_score"] = c_score

        combined = (
            self.w_format * f_score
            + self.w_arith * a_score
            + self.w_consist * c_score
        )
        return float(combined)

    @classmethod
    def tune_weights_on_validation(
        cls,
        validation_pools: List[Tuple[Sequence[CandidateTrace], str]],
        grid_step: float = 0.1,
    ) -> CombinedVerifier:
        """
        Grid search on validation candidate pools to find optimal weights (w_f, w_a, w_c)
        maximizing validation Exact Match Accuracy.
        Zero data leakage: only uses validation_pools and validation ground truth.
        """
        best_acc = -1.0
        best_weights = (0.2, 0.4, 0.4)

        steps = int(round(1.0 / grid_step))
        for i in range(steps + 1):
            wf = i * grid_step
            for j in range(steps + 1 - i):
                wa = j * grid_step
                wc = round(1.0 - wf - wa, 4)
                if wc < -1e-5:
                    continue
                wc = max(0.0, wc)

                verifier = cls(w_format=wf, w_arith=wa, w_consist=wc)
                correct = 0
                total = len(validation_pools)

                for pool, gt_ans in validation_pools:
                    best_cand, _ = verifier.rerank(pool)
                    if best_cand and best_cand.is_valid_answer and best_cand.normalized_answer is not None:
                        if GSM8KAnswerParser.is_exact_match(best_cand.normalized_answer, gt_ans, strict=False):
                            correct += 1

                acc = correct / total if total > 0 else 0.0
                if acc > best_acc:
                    best_acc = acc
                    best_weights = (wf, wa, wc)

        return cls(w_format=best_weights[0], w_arith=best_weights[1], w_consist=best_weights[2])
