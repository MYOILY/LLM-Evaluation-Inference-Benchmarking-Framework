"""Run an evaluation set and attach latency, throughput, and memory."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from llmeval.evaluation.dataset import EvalItem
from llmeval.evaluation.scorers import score_prediction
from llmeval.inference.runner import timed_generate
from llmeval.metrics.latency import latency_summary
from llmeval.metrics.memory import MemoryMonitor
from llmeval.metrics.throughput import throughput_summary
from llmeval.models.base import GenerationRequest, ModelAdapter, ModelError


def _mean_scores(rows: list[dict[str, float]]) -> dict[str, float] | None:
    if not rows:
        return None
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def run_benchmark(
    model: ModelAdapter,
    items: list[EvalItem],
    *,
    dataset: str,
    max_tokens: int = 64,
    temperature: float = 0.0,
) -> dict:
    """Evaluate ``items`` sequentially. A single item failure is recorded and the run continues."""
    if not items:
        raise ValueError("benchmark requires at least one item")

    item_reports: list[dict] = []
    with MemoryMonitor() as memory:
        wall_started = time.perf_counter()
        for item in items:
            request = GenerationRequest(
                prompt=item.prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            try:
                generated = timed_generate(model, request)
            except ModelError as exc:
                item_reports.append(
                    {
                        "id": item.id,
                        "prompt": item.prompt,
                        "expected": item.expected,
                        "output": None,
                        "error": str(exc),
                        "scores": None,
                        "latency_ms": None,
                        "ttft_ms": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "tokens_estimated": None,
                    }
                )
                continue
            item_reports.append(
                {
                    "id": item.id,
                    "prompt": item.prompt,
                    "expected": item.expected,
                    "output": generated.text,
                    "error": None,
                    "scores": score_prediction(generated.text, item.expected),
                    "latency_ms": generated.latency_ms,
                    "ttft_ms": generated.ttft_ms,
                    "prompt_tokens": generated.prompt_tokens,
                    "completion_tokens": generated.completion_tokens,
                    "tokens_estimated": generated.tokens_estimated,
                }
            )
        wall_time_s = time.perf_counter() - wall_started
    memory_summary = memory.summary()

    successes = [row for row in item_reports if row["error"] is None]
    latencies = [row["latency_ms"] for row in successes]
    ttfts = [row["ttft_ms"] for row in successes]
    scores = _mean_scores([row["scores"] for row in successes])
    prompt_tokens = sum(row["prompt_tokens"] for row in successes)
    completion_tokens = sum(row["completion_tokens"] for row in successes)
    return {
        "id": uuid.uuid4().hex[:12],
        "model": model.name,
        "model_kind": model.kind,
        "dataset": dataset,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "settings": {"max_tokens": max_tokens, "temperature": temperature},
        "dataset_size": len(items),
        "completed": len(successes),
        "errors": len(item_reports) - len(successes),
        "scores": scores,
        "latency_ms": latency_summary(latencies),
        "ttft_ms": latency_summary(ttfts),
        "throughput": throughput_summary(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_time_s=wall_time_s,
            completed_requests=len(successes),
        ),
        "tokens_estimated": any(row["tokens_estimated"] for row in successes),
        "memory": memory_summary,
        "items": item_reports,
    }
