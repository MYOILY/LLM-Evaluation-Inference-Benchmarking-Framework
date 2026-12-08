"""Single-stream token throughput.

The figure is completion tokens divided by wall-clock time for the run.
It describes one sequential client, not a batched serving stack.
"""

from __future__ import annotations


def throughput_summary(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    wall_time_s: float,
    completed_requests: int,
) -> dict[str, float | int]:
    if wall_time_s < 0:
        raise ValueError("wall_time_s must be non-negative")
    safe_wall = wall_time_s if wall_time_s > 0 else 0.0
    output_rate = (completion_tokens / safe_wall) if safe_wall else 0.0
    request_rate = (completed_requests / safe_wall) if safe_wall else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "wall_time_s": wall_time_s,
        "output_tokens_per_second": output_rate,
        "requests_per_second": request_rate,
        "completed_requests": completed_requests,
    }
