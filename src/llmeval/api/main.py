"""HTTP API and dashboard."""

from __future__ import annotations

from pathlib import Path

import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from llmeval import __version__
from llmeval.api.schemas import (
    BenchmarkRequest,
    GenerateRequest,
    HealthOut,
    ModelOut,
    RegisterModelRequest,
    SystemOut,
)
from llmeval.benchmarks.runner import run_benchmark
from llmeval.benchmarks.store import BenchmarkStore
from llmeval.evaluation.dataset import EvalItem, load_sample_dataset
from llmeval.inference.runner import timed_generate
from llmeval.models.base import GenerationRequest, ModelError
from llmeval.models.registry import ModelRegistry
from llmeval.paths import runs_dir

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(runs_path: Path | None = None) -> FastAPI:
    app = FastAPI(
        title="LLM Evaluation Inference Benchmarking Framework",
        version=__version__,
    )
    app.state.registry = ModelRegistry()
    app.state.store = BenchmarkStore(runs_path or runs_dir())
    psutil.cpu_percent(interval=None)

    @app.get("/api/health", response_model=HealthOut)
    def health() -> HealthOut:
        return HealthOut(status="ok", version=__version__)

    @app.get("/api/system", response_model=SystemOut)
    def system() -> SystemOut:
        process = psutil.Process()
        virtual = psutil.virtual_memory()
        return SystemOut(
            process_rss_bytes=process.memory_info().rss,
            system_memory_total_bytes=virtual.total,
            system_memory_used_bytes=virtual.used,
            cpu_percent=psutil.cpu_percent(interval=None),
        )

    @app.get("/api/models", response_model=list[ModelOut])
    def list_models(request: Request) -> list[dict[str, str]]:
        return request.app.state.registry.list()

    @app.post("/api/models", response_model=ModelOut)
    def register_model(body: RegisterModelRequest, request: Request) -> dict[str, str]:
        if body.name == "mock":
            raise HTTPException(status_code=409, detail="the mock model is built in")
        try:
            model = request.app.state.registry.register_openai_compatible(
                body.name,
                body.base_url,
                body.model_id,
                api_key=body.api_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"name": model.name, "kind": model.kind}

    @app.get("/api/datasets/sample")
    def sample_dataset() -> dict:
        items = load_sample_dataset()
        return {
            "name": "sample",
            "items": [
                {"id": item.id, "prompt": item.prompt, "expected": item.expected} for item in items
            ],
        }

    @app.post("/api/generate")
    def generate(body: GenerateRequest, request: Request) -> dict:
        model = _model_or_404(request, body.model)
        try:
            result = timed_generate(
                model,
                GenerationRequest(
                    prompt=body.prompt,
                    max_tokens=body.max_tokens,
                    temperature=body.temperature,
                ),
            )
        except ModelError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "text": result.text,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "latency_ms": result.latency_ms,
            "ttft_ms": result.ttft_ms,
            "model": result.model,
            "tokens_estimated": result.tokens_estimated,
        }

    @app.post("/api/benchmarks")
    def create_benchmark(body: BenchmarkRequest, request: Request) -> dict:
        model = _model_or_404(request, body.model)
        if body.items is None:
            dataset_name = "sample"
            items = load_sample_dataset()
        else:
            dataset_name = "inline"
            items = [
                EvalItem(
                    id=item.id.strip() or f"item-{index}",
                    prompt=item.prompt,
                    expected=item.expected,
                )
                for index, item in enumerate(body.items, start=1)
            ]
        report = run_benchmark(
            model,
            items,
            dataset=dataset_name,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
        )
        request.app.state.store.save(report)
        return report

    @app.get("/api/benchmarks")
    def list_benchmarks(request: Request) -> list[dict]:
        return request.app.state.store.list_summaries()

    @app.get("/api/benchmarks/{report_id}")
    def get_benchmark(report_id: str, request: Request) -> dict:
        report = request.app.state.store.get(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail="benchmark not found")
        return report

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _model_or_404(request: Request, name: str):
    try:
        return request.app.state.registry.get(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown model '{name}'") from exc


app = create_app()
