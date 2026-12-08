"""JSONL evaluation sets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from llmeval.paths import data_dir


@dataclass(frozen=True)
class EvalItem:
    id: str
    prompt: str
    expected: str


def load_jsonl(path: Path) -> list[EvalItem]:
    if not path.is_file():
        raise FileNotFoundError(path)
    items: list[EvalItem] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
        try:
            prompt = str(payload["prompt"]).strip()
            expected = str(payload["expected"]).strip()
        except KeyError as exc:
            raise ValueError(f"{path}:{line_number}: missing {exc.args[0]}") from exc
        if not prompt or not expected:
            raise ValueError(f"{path}:{line_number}: prompt and expected must be non-empty")
        item_id = str(payload.get("id") or f"line-{line_number}")
        items.append(EvalItem(id=item_id, prompt=prompt, expected=expected))
    if not items:
        raise ValueError(f"{path} has no evaluation items")
    return items


def sample_dataset_path() -> Path:
    return data_dir() / "sample_eval.jsonl"


def load_sample_dataset() -> list[EvalItem]:
    return load_jsonl(sample_dataset_path())
