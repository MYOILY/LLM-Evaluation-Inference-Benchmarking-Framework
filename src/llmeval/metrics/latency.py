"""End-to-end latency summaries."""

from __future__ import annotations

import math


def percentile(values: list[float], fraction: float) -> float:
    """Linear-interpolated percentile. ``fraction`` is between 0 and 1."""
    if not values:
        raise ValueError("percentile requires at least one value")
    if fraction < 0 or fraction > 1:
        raise ValueError("fraction must be between 0 and 1")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def latency_summary(values_ms: list[float]) -> dict[str, float] | None:
    """Return mean and percentile latency in milliseconds, or None if empty."""
    if not values_ms:
        return None
    return {
        "mean": sum(values_ms) / len(values_ms),
        "p50": percentile(values_ms, 0.50),
        "p95": percentile(values_ms, 0.95),
        "p99": percentile(values_ms, 0.99),
        "min": min(values_ms),
        "max": max(values_ms),
    }
