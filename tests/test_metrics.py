import math

import pytest

from llmeval.metrics.latency import latency_summary, percentile
from llmeval.metrics.memory import MemoryMonitor
from llmeval.metrics.throughput import throughput_summary
from llmeval.metrics.tokens import count_tokens


def test_percentile_interpolates_even_sample():
    values = [float(n) for n in range(1, 11)]
    assert percentile(values, 0.50) == pytest.approx(5.5)
    assert percentile(values, 0.95) == pytest.approx(9.55)
    assert percentile(values, 0.99) == pytest.approx(9.91)


def test_percentile_single_value_and_guards():
    assert percentile([4.0], 0.95) == 4.0
    with pytest.raises(ValueError):
        percentile([], 0.5)
    with pytest.raises(ValueError):
        percentile([1.0], 1.1)


def test_latency_summary_shape():
    summary = latency_summary([10.0, 20.0, 30.0])
    assert summary is not None
    assert summary["min"] == 10
    assert summary["max"] == 30
    assert summary["mean"] == 20
    assert summary["p50"] == 20
    assert latency_summary([]) is None


def test_throughput_is_single_stream_tokens_over_wall_clock():
    summary = throughput_summary(
        prompt_tokens=30,
        completion_tokens=30,
        wall_time_s=3.0,
        completed_requests=3,
    )
    assert summary["output_tokens_per_second"] == pytest.approx(10.0)
    assert summary["requests_per_second"] == pytest.approx(1.0)


def test_throughput_zero_wall_time_does_not_divide():
    summary = throughput_summary(
        prompt_tokens=0,
        completion_tokens=5,
        wall_time_s=0.0,
        completed_requests=1,
    )
    assert summary["output_tokens_per_second"] == 0.0


def test_count_tokens_uses_whitespace():
    assert count_tokens("William Shakespeare") == 2
    assert count_tokens("  ") == 0
    assert count_tokens("") == 0


def test_memory_monitor_records_baseline_and_peak():
    with MemoryMonitor(interval=0.01) as monitor:
        blob = bytearray(1_000_000)
        assert len(blob) == 1_000_000
    summary = monitor.summary()
    assert summary["peak_bytes"] >= summary["baseline_bytes"]
    assert summary["delta_bytes"] == summary["peak_bytes"] - summary["baseline_bytes"]
    assert math.isfinite(summary["peak_bytes"])
