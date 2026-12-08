"""JSON persistence for benchmark reports."""

from __future__ import annotations

import json
import threading
from pathlib import Path


class BenchmarkStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def save(self, report: dict) -> dict:
        path = self.directory / f"{report['id']}.json"
        payload = json.dumps(report, indent=2)
        with self._lock:
            path.write_text(payload, encoding="utf-8")
        return report

    def get(self, report_id: str) -> dict | None:
        path = self._path(report_id)
        if path is None or not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list_summaries(self) -> list[dict]:
        summaries: list[dict] = []
        for path in self.directory.glob("*.json"):
            report = json.loads(path.read_text(encoding="utf-8"))
            summaries.append(
                {
                    "id": report["id"],
                    "model": report["model"],
                    "dataset": report["dataset"],
                    "created_at": report["created_at"],
                    "completed": report["completed"],
                    "errors": report["errors"],
                    "scores": report["scores"],
                }
            )
        summaries.sort(key=lambda row: row["created_at"], reverse=True)
        return summaries

    def _path(self, report_id: str) -> Path | None:
        if "/" in report_id or "\\" in report_id or report_id in {"", ".", ".."}:
            return None
        path = (self.directory / f"{report_id}.json").resolve()
        if path.parent != self.directory.resolve():
            return None
        return path
