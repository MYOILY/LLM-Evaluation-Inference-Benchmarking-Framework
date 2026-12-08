from fastapi.testclient import TestClient

from llmeval.api.main import create_app


def test_health_models_and_dashboard(tmp_path):
    client = TestClient(create_app(tmp_path))
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    models = client.get("/api/models").json()
    assert models == [{"name": "mock", "kind": "mock"}]

    system = client.get("/api/system")
    assert system.status_code == 200
    assert system.json()["process_rss_bytes"] > 0

    page = client.get("/")
    assert page.status_code == 200
    assert "LLMEVAL" in page.text
    assert client.get("/static/app.js").status_code == 200


def test_generate_and_benchmark_round_trip(tmp_path):
    client = TestClient(create_app(tmp_path))
    generated = client.post(
        "/api/generate",
        json={"model": "mock", "prompt": "What is the capital of France?", "max_tokens": 16},
    )
    assert generated.status_code == 200
    assert generated.json()["text"] == "Paris"

    missing = client.post("/api/generate", json={"model": "missing", "prompt": "hi"})
    assert missing.status_code == 404

    sample = client.get("/api/datasets/sample").json()
    report = client.post(
        "/api/benchmarks",
        json={"model": "mock", "max_tokens": 32, "items": sample["items"]},
    )
    assert report.status_code == 200
    body = report.json()
    assert body["scores"]["normalized_match"] == 1
    assert body["dataset"] == "inline"

    listed = client.get("/api/benchmarks").json()
    assert listed[0]["id"] == body["id"]
    fetched = client.get(f"/api/benchmarks/{body['id']}")
    assert fetched.status_code == 200
    assert len(fetched.json()["items"]) == 8
    assert client.get("/api/benchmarks/does-not-exist").status_code == 404


def test_register_local_endpoint_and_reject_mock_name(tmp_path):
    client = TestClient(create_app(tmp_path))
    created = client.post(
        "/api/models",
        json={"name": "ollama", "base_url": "http://127.0.0.1:11434", "model_id": "llama3.2"},
    )
    assert created.status_code == 200
    assert created.json()["kind"] == "openai_compatible"
    names = {row["name"] for row in client.get("/api/models").json()}
    assert names == {"mock", "ollama"}

    conflict = client.post(
        "/api/models",
        json={"name": "mock", "base_url": "http://127.0.0.1:11434", "model_id": "x"},
    )
    assert conflict.status_code == 409

    empty = client.post("/api/benchmarks", json={"model": "mock", "items": []})
    assert empty.status_code == 422
