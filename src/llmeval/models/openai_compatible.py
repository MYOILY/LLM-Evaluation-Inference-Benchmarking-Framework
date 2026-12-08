"""Client for local OpenAI-compatible servers (Ollama, vLLM, llama.cpp, LM Studio)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Iterator

import httpx

from llmeval.models.base import GenerationRequest, ModelError, TokenChunk


def normalize_base_url(url: str) -> str:
    """Accept either ``http://host:11434`` or ``http://host:11434/v1``."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url is required")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def parse_sse_line(line: str) -> str | None:
    """Return the data payload of an SSE line, or None if the line is not data."""
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return None
    return stripped[5:].strip()


def extract_stream_piece(payload: dict) -> tuple[str, int | None, int | None]:
    """Pull text and optional usage counts from one chat-completions chunk."""
    choices = payload.get("choices") or []
    text = ""
    if choices:
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str):
            text = content
    usage = payload.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    prompt = int(prompt_tokens) if isinstance(prompt_tokens, int) else None
    completion = int(completion_tokens) if isinstance(completion_tokens, int) else None
    return text, prompt, completion


class OpenAICompatibleModel:
    """Stream completions from a local OpenAI-compatible HTTP server."""

    kind = "openai_compatible"

    def __init__(
        self,
        name: str,
        base_url: str,
        model_id: str,
        api_key: str = "not-needed",
        client: httpx.Client | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        if not model_id.strip():
            raise ValueError("model_id is required")
        self.name = name
        self.base_url = normalize_base_url(base_url)
        self.model_id = model_id.strip()
        self.api_key = api_key
        self._client = client
        self._timeout = timeout_s

    @contextmanager
    def _open_client(self):
        if self._client is not None:
            yield self._client
            return
        timeout = httpx.Timeout(self._timeout, connect=5.0)
        with httpx.Client(timeout=timeout) as client:
            yield client

    def stream(self, request: GenerationRequest) -> Iterator[TokenChunk]:
        payload = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/chat/completions"
        try:
            with self._open_client() as client:
                with client.stream("POST", url, json=payload, headers=headers) as response:
                    if response.status_code >= 400:
                        body = response.read().decode("utf-8", errors="replace")[:500]
                        raise ModelError(f"{response.status_code}: {body}")
                    for line in response.iter_lines():
                        data = parse_sse_line(line)
                        if data is None:
                            continue
                        if data == "[DONE]":
                            break
                        try:
                            parsed = json.loads(data)
                        except json.JSONDecodeError as exc:
                            raise ModelError(f"invalid stream chunk: {data[:120]}") from exc
                        text, prompt_tokens, completion_tokens = extract_stream_piece(parsed)
                        if not text and prompt_tokens is None and completion_tokens is None:
                            continue
                        yield TokenChunk(
                            text=text,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                        )
        except ModelError:
            raise
        except httpx.HTTPError as exc:
            raise ModelError(str(exc)) from exc
