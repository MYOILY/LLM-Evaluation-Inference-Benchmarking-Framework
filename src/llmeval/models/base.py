"""Shared generation types and the model adapter contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol


class ModelError(RuntimeError):
    """A model backend failed while producing a completion."""


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    max_tokens: int = 64
    temperature: float = 0.0


@dataclass(frozen=True)
class TokenChunk:
    text: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    ttft_ms: float
    model: str
    tokens_estimated: bool


class ModelAdapter(Protocol):
    """Streaming completion interface implemented by every backend."""

    name: str
    kind: str

    def stream(self, request: GenerationRequest) -> Iterator[TokenChunk]:
        """Yield text as it is produced. Raise ModelError on backend failure."""
