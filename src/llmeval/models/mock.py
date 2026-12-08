"""Deterministic local model used for tests, CI, and offline demos."""

from __future__ import annotations

import time
from typing import Iterator

from llmeval.evaluation.scorers import normalize_text
from llmeval.models.base import GenerationRequest, TokenChunk

_RAW_KNOWLEDGE = {
    "What is the capital of France?": "Paris",
    "What is the capital of Japan?": "Tokyo",
    "What is 2 + 2?": "4",
    "Which planet is known as the Red Planet?": "Mars",
    "What is the chemical symbol for water?": "H2O",
    "Who wrote Romeo and Juliet?": "William Shakespeare",
    "What is the largest ocean on Earth?": "Pacific",
    "What programming language is this framework written in?": "Python",
}
KNOWLEDGE: dict[str, str] = {normalize_text(prompt): answer for prompt, answer in _RAW_KNOWLEDGE.items()}


class MockModel:
    """Answer a fixed knowledge set. Temperature is ignored so runs are repeatable."""

    kind = "mock"

    def __init__(self, name: str = "mock", word_delay_s: float = 0.0) -> None:
        self.name = name
        self.word_delay_s = word_delay_s

    def _answer(self, prompt: str, max_tokens: int) -> str:
        text = KNOWLEDGE.get(normalize_text(prompt), "I don't know")
        words = text.split(" ")
        if max_tokens < len(words):
            return " ".join(words[:max_tokens])
        return text

    def stream(self, request: GenerationRequest) -> Iterator[TokenChunk]:
        words = self._answer(request.prompt, request.max_tokens).split(" ")
        produced: list[str] = []
        for index, word in enumerate(words):
            if self.word_delay_s:
                time.sleep(self.word_delay_s)
            produced.append(word)
            piece = word if index == 0 else f" {word}"
            yield TokenChunk(
                text=piece,
                prompt_tokens=None,
                completion_tokens=len(produced),
            )
