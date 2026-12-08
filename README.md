# LLM Evaluation Inference Benchmarking Framework

LLMEVAL runs a local model through a fixed question set and reports answer quality, latency, token throughput, and process memory. A built-in mock model makes the whole path runnable offline. Point the same API at Ollama, vLLM, llama.cpp, or LM Studio when you want a real model.

## Feature map

| Feature | Where it lives |
| --- | --- |
| Local LLM inference | `OpenAICompatibleModel` streams from a local OpenAI-compatible server. `MockModel` answers a fixed set with no network. |
| Automated model evaluation | `run_benchmark` scores every item with exact match, normalized match, contains, and token F1. |
| Latency measurement | Time to first token, end-to-end latency, and p50 / p95 / p99. |
| Token throughput | Completion tokens divided by wall-clock time of the sequential run. |
| Memory monitoring | A background sampler records process RSS baseline, peak, and delta during the run. |
| Modular model interfaces | Every backend implements `stream()`. The registry is the only place that knows concrete classes. |
| REST API | FastAPI under `/api`. |
| Interactive dashboard | Served at `/`. |
| Automated testing | `pytest` covers metrics, scoring, both model backends, and the HTTP API. |
| Docker deployment | `Dockerfile` and `docker-compose.yml`. |
| GitHub Actions | `.github/workflows/ci.yml` runs the tests and builds the image. |

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
uvicorn llmeval.api.main:app --reload
```

Open http://127.0.0.1:8000 and run the sample set. The mock model is selected by default.

To measure a real local model, start the server (Ollama on port 11434 is the usual case), then register it in the dashboard:

- Base URL: `http://127.0.0.1:11434`
- Model id: the name from `ollama list`, for example `llama3.2`

The same registration is `POST /api/models`:

```bash
curl -s localhost:8000/api/models \
  -H 'content-type: application/json' \
  -d '{"name":"ollama","base_url":"http://127.0.0.1:11434","model_id":"llama3.2"}'
```

`POST /api/benchmarks` with no `items` field runs `data/sample_eval.jsonl`. Pass `items` to score your own prompts. Reports are written to `data/runs/`.

## Docker

```bash
docker compose up --build
```

The dashboard is on port 8000. From inside the container, a model server on the host is reachable at `http://host.docker.internal:11434` on Docker Desktop.

## Layout

```
src/llmeval/
  models/        adapter contract, mock backend, OpenAI-compatible client, registry
  inference/     timed generation (TTFT and end-to-end)
  evaluation/    JSONL datasets and scorers
  metrics/       percentiles, throughput, RSS sampler
  benchmarks/    run orchestration and JSON storage
  api/           FastAPI routes
  static/        dashboard
```

Token counts prefer the usage object returned by the server. When a backend does not send one, the framework counts whitespace tokens and sets `tokens_estimated`. The mock model always estimates. Throughput is single-stream: one request at a time, not a batched serving measurement.
