import json

import httpx
import pytest

from llmeval.benchmarks.runner import run_benchmark
from llmeval.evaluation.dataset import EvalItem, load_sample_dataset
from llmeval.inference.runner import timed_generate
from llmeval.models.base import GenerationRequest, ModelError, TokenChunk
from llmeval.models.mock import MockModel
from llmeval.models.openai_compatible import (
    OpenAICompatibleModel,
    extract_stream_piece,
    normalize_base_url,
    parse_sse_line,
)
from llmeval.models.registry import ModelRegistry


def test_mock_answers_sample_set_and_truncates():
    model = MockModel()
    result = timed_generate(model, GenerationRequest(prompt="What is the capital of France?"))
    assert result.text == "Paris"
    assert result.ttft_ms <= result.latency_ms
    assert result.tokens_estimated is True

    long = timed_generate(
        model,
        GenerationRequest(prompt="Who wrote Romeo and Juliet?", max_tokens=1),
    )
    assert long.text == "William"
    assert long.completion_tokens == 1


def test_mock_unknown_prompt():
    result = timed_generate(MockModel(), GenerationRequest(prompt="What is the airspeed of a swallow?"))
    assert result.text == "I don't know"


def test_benchmark_sample_is_perfect_on_mock():
    report = run_benchmark(MockModel(), load_sample_dataset(), dataset="sample", max_tokens=32)
    assert report["scores"]["normalized_match"] == 1
    assert report["scores"]["exact_match"] == 1
    assert report["errors"] == 0
    assert report["throughput"]["completion_tokens"] > 0
    assert report["latency_ms"]["p95"] >= report["latency_ms"]["p50"]
    assert report["memory"]["peak_bytes"] >= report["memory"]["baseline_bytes"]


class _BoomModel:
    name = "boom"
    kind = "test"

    def stream(self, request: GenerationRequest):
        if "fail" in request.prompt:
            raise ModelError("backend down")
        yield TokenChunk(text="ok")


def test_benchmark_records_item_errors_and_continues():
    items = [
        EvalItem(id="ok", prompt="hello", expected="ok"),
        EvalItem(id="bad", prompt="fail this", expected="ok"),
    ]
    report = run_benchmark(_BoomModel(), items, dataset="inline")
    assert report["completed"] == 1
    assert report["errors"] == 1
    assert report["items"][1]["error"] == "backend down"
    assert report["scores"]["exact_match"] == 1


def test_registry_rejects_bad_names_and_lists_mock():
    registry = ModelRegistry()
    assert registry.list()[0]["kind"] == "mock"
    with pytest.raises(ValueError):
        registry.register(MockModel(name="has space"))
    model = registry.register_openai_compatible("ollama", "http://127.0.0.1:11434", "llama3.2")
    assert model.base_url == "http://127.0.0.1:11434/v1"
    assert registry.get("ollama").kind == "openai_compatible"


def test_sse_helpers():
    assert parse_sse_line("data: [DONE]") == "[DONE]"
    assert parse_sse_line(": keep-alive") is None
    assert normalize_base_url("http://localhost:11434/") == "http://localhost:11434/v1"
    assert normalize_base_url("http://localhost:11434/v1") == "http://localhost:11434/v1"
    text, prompt, completion = extract_stream_piece(
        {"choices": [{"delta": {"content": "Pa"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    )
    assert (text, prompt, completion) == ("Pa", 3, 1)


def test_openai_compatible_stream_parses_sse():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        assert payload["model"] == "llama3.2"
        assert payload["stream"] is True
        body = "\n".join(
            [
                'data: {"choices":[{"delta":{"content":"Pa"}}]}',
                "",
                'data: {"choices":[{"delta":{"content":"ris"}}],"usage":{"prompt_tokens":4,"completion_tokens":1}}',
                "",
                "data: [DONE]",
                "",
            ]
        )
        return httpx.Response(200, text=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    model = OpenAICompatibleModel(
        "local",
        "http://127.0.0.1:11434",
        "llama3.2",
        client=client,
    )
    result = timed_generate(model, GenerationRequest(prompt="capital?"))
    assert result.text == "Paris"
    assert result.prompt_tokens == 4
    assert result.completion_tokens == 1
    assert result.tokens_estimated is False


def test_openai_compatible_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="missing model")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    model = OpenAICompatibleModel("local", "http://127.0.0.1:11434/v1", "nope", client=client)
    with pytest.raises(ModelError, match="404"):
        list(model.stream(GenerationRequest(prompt="hi")))
