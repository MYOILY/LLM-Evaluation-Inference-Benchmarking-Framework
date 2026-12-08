"""Reference-based scores for short answers."""

from __future__ import annotations

import re
import string
from collections import Counter

_SPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation, and collapse whitespace."""
    lowered = text.lower()
    without_punct = "".join(ch for ch in lowered if ch not in string.punctuation)
    return _SPACE.sub(" ", without_punct).strip()


def exact_match(prediction: str, expected: str) -> float:
    return float(prediction.strip() == expected.strip())


def normalized_match(prediction: str, expected: str) -> float:
    return float(normalize_text(prediction) == normalize_text(expected))


def contains_expected(prediction: str, expected: str) -> float:
    expected_norm = normalize_text(expected)
    if not expected_norm:
        return 0.0
    return float(expected_norm in normalize_text(prediction))


def token_f1(prediction: str, expected: str) -> float:
    """F1 over whitespace tokens after normalization."""
    predicted_tokens = normalize_text(prediction).split()
    expected_tokens = normalize_text(expected).split()
    if not predicted_tokens and not expected_tokens:
        return 1.0
    if not predicted_tokens or not expected_tokens:
        return 0.0
    overlap = Counter(predicted_tokens) & Counter(expected_tokens)
    shared = sum(overlap.values())
    if shared == 0:
        return 0.0
    precision = shared / len(predicted_tokens)
    recall = shared / len(expected_tokens)
    return 2 * precision * recall / (precision + recall)


def score_prediction(prediction: str, expected: str) -> dict[str, float]:
    return {
        "exact_match": exact_match(prediction, expected),
        "normalized_match": normalized_match(prediction, expected),
        "contains": contains_expected(prediction, expected),
        "token_f1": token_f1(prediction, expected),
    }
