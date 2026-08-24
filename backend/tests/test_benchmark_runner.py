import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.run_benchmarks import latency_stats


def test_latency_stats_reports_total_mean_and_percentiles():
    assert latency_stats([4.0, 1.0, 3.0, 2.0]) == {
        "samples": 4,
        "total": 10.0,
        "mean": 2.5,
        "p50": 2.5,
        "p95": 4.0,
        "min": 1.0,
        "max": 4.0,
    }
    assert latency_stats([]) == {}
