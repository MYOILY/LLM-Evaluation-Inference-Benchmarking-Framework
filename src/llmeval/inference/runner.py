"""Measure time-to-first-token and end-to-end latency around a model stream."""

from __future__ import annotations

import time

from llmeval.metrics.tokens import count_tokens
from llmeval.models.base import GenerationRequest, GenerationResult, ModelAdapter, ModelError


def timed_generate(model: ModelAdapter, request: GenerationRequest) -> GenerationResult:
    """Consume ``model.stream`` and attach wall-clock measurements.

    Time-to-first-token is the moment the first non-empty text chunk arrives.
    Token totals prefer the backend's usage report. If it never arrives, the
    count is a whitespace estimate and ``tokens_estimated`` is true.
    """
    if not request.prompt.strip():
        raise ModelError("prompt is empty")

    started = time.perf_counter()
    first_text_at: float | None = None
    parts: list[str] = []
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    try:
        for chunk in model.stream(request):
            now = time.perf_counter()
            if chunk.text:
                if first_text_at is None:
                    first_text_at = now
                parts.append(chunk.text)
            if chunk.prompt_tokens is not None:
                prompt_tokens = chunk.prompt_tokens
            if chunk.completion_tokens is not None:
                completion_tokens = chunk.completion_tokens
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError(str(exc)) from exc

    finished = time.perf_counter()
    text = "".join(parts).strip()
    estimated = prompt_tokens is None or completion_tokens is None
    if prompt_tokens is None:
        prompt_tokens = count_tokens(request.prompt)
    if completion_tokens is None:
        completion_tokens = count_tokens(text)
    latency_ms = (finished - started) * 1000
    ttft_ms = ((first_text_at or finished) - started) * 1000
    return GenerationResult(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
        model=model.name,
        tokens_estimated=estimated,
    )
