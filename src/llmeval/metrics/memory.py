"""Sample process RSS while a benchmark is running."""

from __future__ import annotations

import threading

import psutil


class MemoryMonitor:
    """Background sampler for the current process resident set size."""

    def __init__(self, interval: float = 0.05) -> None:
        if interval <= 0:
            raise ValueError("interval must be positive")
        self.interval = interval
        self.samples: list[int] = []
        self.baseline: int = 0
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> MemoryMonitor:
        self.baseline = self._process.memory_info().rss
        self.samples = [self.baseline]
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, name="llmeval-memory", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        self.samples.append(self._process.memory_info().rss)

    def _sample(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self._process.memory_info().rss)
            self._stop.wait(self.interval)

    def summary(self) -> dict[str, int]:
        peak = max(self.samples) if self.samples else self.baseline
        return {
            "baseline_bytes": self.baseline,
            "peak_bytes": peak,
            "delta_bytes": peak - self.baseline,
        }
