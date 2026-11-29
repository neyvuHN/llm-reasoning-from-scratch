"""
Robust parser and normalizer for GSM8K model outputs and ground truth answers.

Strict Scientific Standards:
1. Exact Numerical Comparison via Decimal:
   - Uses Python's decimal.Decimal to eliminate float roundoff and formatting artifacts.
   - Strips currency signs ($ € £ ¥), percentage signs (%), thousand-separator commas.
   - Properly normalizes negative signs (e.g., "- 5" -> "-5") without altering magnitude.
2. Dual Extraction Modes:
   - Strict: Requires answer to be enclosed in matching <answer>...</answer> tags.
   - Flexible: Falls back to '####' and last numerical expression if tags are omitted.
   - Prevents false-positive inflation where model solves nothing but emits a number in reasoning.
3. Separation of Strict and Flexible Normalization:
   - Strict normalizer only accepts valid numeric Decimal representations (never returns raw text).
   - Flexible normalizer extracts the trailing numeric expression from text.
   - Removes thousand commas before regex token search so "1,000" is never truncated to "000".
4. Format Compliance Verification:
   - CoT: Requires properly ordered, non-empty <think>...</think> and <answer>...</answer>.
   - Answer-only: Requires non-empty <answer>...</answer> and NO <think> tags.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Any, Dict, Optional, Tuple


class GSM8KAnswerParser:
    """Parser and Decimal normalizer for GSM8K completions and answers."""

    _THINK_REGEX = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
    _STRICT_ANSWER_TAG_REGEX = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
    _FLEXIBLE_ANSWER_TAG_REGEX = re.compile(r"<answer>(.*?)(?:</answer>|$)", re.DOTALL | re.IGNORECASE)
    _GSM8K_HASH_REGEX = re.compile(r"####\s*([^\n\r]+)")
    _NUMBER_REGEX = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    _STRICT_NUMERIC_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")

    @classmethod
    def extract_reasoning(cls, text: str) -> Optional[str]:
        """Extracts text inside <think>...</think> tags if present."""
        if not text:
            return None
        match = cls._THINK_REGEX.search(text)
        if match:
            return match.group(1).strip()
        if "<think>" in text:
            after = text.split("<think>", 1)[1]
            if "<answer>" in after:
                return after.split("<answer>", 1)[0].strip()
            return after.strip()
        return None

    @classmethod
    def extract_answer_strict(cls, text: str) -> Optional[str]:
        """
        Strict answer extraction: ONLY extracts content enclosed in <answer>...</answer>.
        If closing tag </answer> is missing or tag is omitted, returns None.
        """
        if not text:
            return None
        match = cls._STRICT_ANSWER_TAG_REGEX.search(text)
        if match:
            ans = match.group(1).strip()
            return ans if ans else None
        return None

    @classmethod
    def extract_answer_flexible(cls, text: str) -> Optional[str]:
        """
        Flexible answer extraction with fallback hierarchy:
        1. Fully closed <answer>...</answer>
        2. Unclosed <answer>... (up to end of string)
        3. '#### answer'
        4. Last numeric token in the response (commas removed first)
        """
        if not text:
            return None

        # 1. Look for fully closed <answer>...</answer>
        strict_ans = cls.extract_answer_strict(text)
        if strict_ans:
            return strict_ans

        # 2. Look for unclosed <answer> tag
        match_flex = cls._FLEXIBLE_ANSWER_TAG_REGEX.search(text)
        if match_flex:
            ans = match_flex.group(1).strip()
            if ans:
                return ans

        # 3. Look for official GSM8K '####' delimiter
        match_hash = cls._GSM8K_HASH_REGEX.search(text)
        if match_hash:
            ans = match_hash.group(1).strip()
            if ans:
                return ans

        # 4. Fallback: Take the LAST numeric expression in the response
        # Clean thousand-separator commas first so "1,000" doesn't become "000"
        cleaned_text = re.sub(r"(?<=\d),(?=\d)", "", text)
        numbers = cls._NUMBER_REGEX.findall(cleaned_text)
        if numbers:
            return numbers[-1].strip()

        return None

    @classmethod
    def extract_answer(cls, text: str, strict: bool = False) -> Optional[str]:
        """Convenience wrapper for answer extraction."""
        if strict:
            return cls.extract_answer_strict(text)
        return cls.extract_answer_flexible(text)

    @classmethod
    def clean_numeric_text(cls, raw: Optional[str]) -> Optional[str]:
        """Strips currency symbols, normalizes sign whitespace, removes thousand commas."""
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None

        # 1. Strip currency symbols and percentage
        text = re.sub(r"[\$€£¥%]", "", text)

        # 2. Collapse whitespace between signs and digits: "- 5" -> "-5"
        text = re.sub(r"([+-])\s+(?=\d)", r"\1", text)

        # 3. Remove thousand-separator commas: "1,000,000" -> "1000000"
        text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
        text = re.sub(r"(?<=\d),(?=\d)", "", text)

        # 4. Strip outer whitespace and trailing period
        text = text.strip().rstrip(".")
        return text if text else None

    @classmethod
    def _to_canonical_decimal_string(cls, val_str: str) -> Optional[str]:
        """Converts numeric string to canonical Decimal string representation."""
        try:
            dec = Decimal(val_str)
            if not dec.is_finite():
                return None
            normalized = dec.normalize()
            if normalized == normalized.to_integral():
                return str(normalized.quantize(Decimal(1)))
            return str(normalized)
        except (InvalidOperation, ValueError):
            return None

    @classmethod
    def normalize_strict_answer(cls, raw: Optional[str]) -> Optional[str]:
        """
        Strict normalization: ONLY accepts clean numeric tokens.
        Never returns raw text if parsing fails (returns None).
        """
        cleaned = cls.clean_numeric_text(raw)
        if not cleaned:
            return None

        if cls._STRICT_NUMERIC_PATTERN.fullmatch(cleaned):
            return cls._to_canonical_decimal_string(cleaned)
        return None

    @classmethod
    def normalize_flexible_answer(cls, raw: Optional[str]) -> Optional[str]:
        """
        Flexible normalization:
        1. Checks if string is directly a valid numeric token.
        2. Otherwise extracts the LAST number from the text.
        Never returns raw text if parsing fails (returns None).
        """
        cleaned = cls.clean_numeric_text(raw)
        if not cleaned:
            return None

        # Direct numeric check
        if cls._STRICT_NUMERIC_PATTERN.fullmatch(cleaned):
            res = cls._to_canonical_decimal_string(cleaned)
            if res is not None:
                return res

        # Extract last number
        nums = cls._NUMBER_REGEX.findall(cleaned)
        if nums:
            candidate = nums[-1].strip()
            res = cls._to_canonical_decimal_string(candidate)
            if res is not None:
                return res

        return None

    @classmethod
    def normalize_numeric_answer(cls, raw: Optional[str], strict: bool = False) -> Optional[str]:
        """Normalizes extracted string to canonical Decimal string representation."""
        if strict:
            return cls.normalize_strict_answer(raw)
        return cls.normalize_flexible_answer(raw)

    @classmethod
    def normalize_answer(cls, raw: Optional[str], strict: bool = False) -> Optional[str]:
        """Alias for normalize_numeric_answer."""
        return cls.normalize_numeric_answer(raw, strict=strict)

    @classmethod
    def is_exact_match(
        cls,
        prediction: Optional[str],
        ground_truth: Optional[str],
        strict: bool = False,
    ) -> bool:
        """
        Exact Match comparison using exact Decimal value equality.
        Never uses arbitrary float tolerances.
        """
        norm_pred = cls.normalize_numeric_answer(prediction, strict=strict)
        norm_gt = cls.normalize_numeric_answer(ground_truth, strict=False)

        if norm_pred is None or norm_gt is None:
            return False

        # Exact string equality after Decimal normalization
        if norm_pred == norm_gt:
            return True

        # Decimal value equality
        try:
            d_pred = Decimal(norm_pred)
            d_gt = Decimal(norm_gt)
            return d_pred == d_gt
        except (InvalidOperation, ValueError):
            return False

    @classmethod
    def check_format_compliance(cls, text: str, mode: str = "cot") -> Dict[str, Any]:
        """
        Verifies structural compliance of the generated text:
        - For mode='cot':
            Must have <think> ... </think> AND <answer> ... </answer> in correct order.
        - For mode='answer_only':
            Must have <answer> ... </answer> and NO <think> tags.
        """
        if not text:
            return {
                "is_valid": False,
                "has_think_start": False,
                "has_think_end": False,
                "has_answer_start": False,
                "has_answer_end": False,
                "properly_ordered": False,
            }

        has_think_start = "<think>" in text
        has_think_end = "</think>" in text
        has_answer_start = "<answer>" in text
        has_answer_end = "</answer>" in text

        if mode == "cot":
            pos_ts = text.find("<think>")
            pos_te = text.find("</think>")
            pos_as = text.find("<answer>")
            pos_ae = text.find("</answer>")

            properly_ordered = (
                has_think_start
                and has_think_end
                and has_answer_start
                and has_answer_end
                and (pos_ts < pos_te < pos_as < pos_ae)
            )

            is_valid = (
                properly_ordered
                and len(text[pos_ts + len("<think>") : pos_te].strip()) > 0
                and len(text[pos_as + len("<answer>") : pos_ae].strip()) > 0
            )

            return {
                "is_valid": is_valid,
                "has_think_start": has_think_start,
                "has_think_end": has_think_end,
                "has_answer_start": has_answer_start,
                "has_answer_end": has_answer_end,
                "properly_ordered": properly_ordered,
            }

        elif mode == "answer_only":
            pos_as = text.find("<answer>")
            pos_ae = text.find("</answer>")
            properly_ordered = (
                has_answer_start
                and has_answer_end
                and (pos_as < pos_ae)
                and (not has_think_start)
                and (not has_think_end)
            )
            is_valid = properly_ordered and len(text[pos_as + len("<answer>") : pos_ae].strip()) > 0

            return {
                "is_valid": is_valid,
                "has_think_start": has_think_start,
                "has_think_end": has_think_end,
                "has_answer_start": has_answer_start,
                "has_answer_end": has_answer_end,
                "properly_ordered": properly_ordered,
            }

        else:
            raise ValueError(f"Unknown format compliance mode: {mode}")


# Functional convenience wrappers
extract_answer = GSM8KAnswerParser.extract_answer
extract_answer_strict = GSM8KAnswerParser.extract_answer_strict
extract_answer_flexible = GSM8KAnswerParser.extract_answer_flexible
extract_reasoning = GSM8KAnswerParser.extract_reasoning
normalize_answer = GSM8KAnswerParser.normalize_answer
normalize_strict_answer = GSM8KAnswerParser.normalize_strict_answer
normalize_flexible_answer = GSM8KAnswerParser.normalize_flexible_answer
normalize_numeric_answer = GSM8KAnswerParser.normalize_numeric_answer
is_exact_match = GSM8KAnswerParser.is_exact_match
check_format_compliance = GSM8KAnswerParser.check_format_compliance
