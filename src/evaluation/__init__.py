"""
Evaluation module for LLM Reasoning from Scratch.
Provides answer parsing, normalization, format validation, and evaluation routines for GSM8K.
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
]
