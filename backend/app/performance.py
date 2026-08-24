from collections import defaultdict, deque
from threading import Lock


class PerformanceRegistry:
    def __init__(self, sample_limit: int = 200) -> None:
        self._samples: dict[str, deque[dict[str, float]]] = defaultdict(
            lambda: deque(maxlen=sample_limit)
        )
        self._lock = Lock()

    def record(self, operation: str, provider: str, timings: dict[str, float]) -> None:
        key = f"{operation}:{provider}"
        sample = {
            name: max(0.0, float(duration))
            for name, duration in timings.items()
        }
        with self._lock:
            self._samples[key].append(sample)

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, round((len(ordered) - 1) * percentile))
        return ordered[index]

    def snapshot(self) -> dict:
        with self._lock:
            copied = {key: list(samples) for key, samples in self._samples.items()}
        report = {}
        for key, samples in copied.items():
            stage_names = sorted({name for sample in samples for name in sample})
            report[key] = {
                "samples": len(samples),
                "stages_ms": {
                    stage: {
                        "avg": round(
                            sum(sample.get(stage, 0.0) for sample in samples) / len(samples),
                            2,
                        ),
                        "p50": round(
                            self._percentile(
                                [sample.get(stage, 0.0) for sample in samples], 0.50
                            ),
                            2,
                        ),
                        "p95": round(
                            self._percentile(
                                [sample.get(stage, 0.0) for sample in samples], 0.95
                            ),
                            2,
                        ),
                    }
                    for stage in stage_names
                },
            }
        return report


def server_timing_header(timings: dict[str, float]) -> str:
    return ", ".join(
        f"{name.replace('_', '-')};dur={duration:.2f}"
        for name, duration in timings.items()
    )


performance = PerformanceRegistry()
