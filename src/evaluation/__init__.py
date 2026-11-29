"""
Evaluation module for LLM Reasoning from Scratch.
Provides answer parsing, normalization, format validation, verifiers, and test-time scaling routines.
"""

from .parser import (
    extract_answer,
    extract_answer_strict,
    extract_answer_flexible,
    extract_reasoning,
    normalize_answer,
    normalize_numeric_answer,
    is_exact_match,
    check_format_compliance,
    GSM8KAnswerParser,
)
from .evaluator import GSM8KEvaluator, EvaluationResult, SamplePrediction
from .verifier import (
    safe_eval_arithmetic_expr,
    BaseVerifier,
    CandidateTrace,
    FormatVerifier,
    ArithmeticVerifier,
    ConsistencyVerifier,
    CombinedVerifier,
)
from .test_time_scaling import (
    VotingResult,
    BestOfNResult,
    SampleCandidatePool,
    TestTimeScalingResult,
    TestTimeScalingEvaluator,
)

__all__ = [
    "extract_answer",
    "extract_answer_strict",
    "extract_answer_flexible",
    "extract_reasoning",
    "normalize_answer",
    "normalize_numeric_answer",
    "is_exact_match",
    "check_format_compliance",
    "GSM8KAnswerParser",
    "GSM8KEvaluator",
    "EvaluationResult",
    "SamplePrediction",
    "safe_eval_arithmetic_expr",
    "BaseVerifier",
    "CandidateTrace",
    "FormatVerifier",
    "ArithmeticVerifier",
    "ConsistencyVerifier",
    "CombinedVerifier",
    "VotingResult",
    "BestOfNResult",
    "SampleCandidatePool",
    "TestTimeScalingResult",
    "TestTimeScalingEvaluator",
]
