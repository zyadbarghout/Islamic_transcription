#!/usr/bin/env python3
"""Run comparable sermon evaluations against isolated Nemotron chunk builds."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "benchmarks" / "results" / "sermon-v1" / "chunk-sweep"


def wait_ready(url: str, process: subprocess.Popen, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    error = "not started"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Nemotron sidecar exited with {process.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                payload = json.load(response)
            if str(payload.get("streaming_pcm", "")).lower() in {"1", "true", "yes"}:
                return payload
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        time.sleep(0.5)
    raise TimeoutError(f"Nemotron did not become ready: {error}")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", nargs="+", type=int, default=[560, 1120])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--pace", choices=("realtime", "accelerated"), default="accelerated")
    parser.add_argument("--speed", type=float, default=4)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--max-audio-seconds", type=float)
    parser.add_argument("--model-root", type=Path, default=ROOT / "models" / "nemotron")
    parser.add_argument(
        "--model-path",
        type=Path,
        help="Use one converted local model directory instead of the model-root resolver",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--startup-timeout", type=float, default=1200)
    args = parser.parse_args()
    if args.split == "test" and not args.unlock_test:
        parser.error("the held-out split requires --unlock-test")
    binary = ROOT / "native" / "nemotron-edge" / ".build" / "release" / "iltp-nemotron-edge"
    if not binary.is_file():
        raise SystemExit("Build the release sidecar with scripts/install_edge_runtime.sh")
    args.output_root.mkdir(parents=True, exist_ok=True)

    matrix: list[dict] = []
    for index, chunk in enumerate(args.chunks):
        port = 51062 + index
        base_url = f"http://127.0.0.1:{port}"
        log_path = args.output_root / f"nemotron-{chunk}ms.log"
        report_path = args.output_root / f"{args.split}-{chunk}ms.json"
        environment = {
            **os.environ,
            "NEMOTRON_PORT": str(port),
            "NEMOTRON_CHUNK_MS": str(chunk),
            "NEMOTRON_MODEL_ROOT": str(args.model_root.resolve()),
            "NEMOTRON_MANAGER_POOL_SIZE": "1",
            "FLUIDAUDIO_VAD_RMS_THRESHOLD": "0",
            "NEMOTRON_URL": base_url,
        }
        if args.model_path:
            environment["NEMOTRON_MODEL_PATH"] = str(args.model_path.resolve())
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [str(binary)],
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
            )
            try:
                health = wait_ready(base_url, process, args.startup_timeout)
                command = [
                    str(ROOT / ".venv" / "bin" / "python"),
                    str(ROOT / "scripts" / "run_sermon_evaluation.py"),
                    "--split",
                    args.split,
                    "--mode",
                    "nemotron",
                    "--pace",
                    args.pace,
                    "--speed",
                    str(args.speed),
                    "--output",
                    str(report_path),
                ]
                if args.unlock_test:
                    command.append("--unlock-test")
                if args.ids:
                    command.extend(["--ids", *args.ids])
                if args.max_audio_seconds is not None:
                    command.extend(["--max-audio-seconds", str(args.max_audio_seconds)])
                subprocess.run(command, check=True, cwd=ROOT, env=environment)
                report = json.loads(report_path.read_text(encoding="utf-8"))
                valid_wers = [
                    float(row["score"]["wer"])
                    for row in report["results"]
                    if row.get("valid_run")
                ]
                matrix.append(
                    {
                        "chunk_ms": chunk,
                        "health": health,
                        "report": str(report_path),
                        "scores_comparable": report["scores_comparable"],
                        "valid_runs": report["valid_runs"],
                        "invalid_runs": report["invalid_runs"],
                        "aggregate_wer": (
                            report["aggregate_score"]["wer"]
                            if report["aggregate_score"]
                            else None
                        ),
                        "p90_window_wer": percentile(valid_wers, 0.90),
                        "worst_window_wer": max(valid_wers, default=None),
                    }
                )
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()

    comparable = [row for row in matrix if row["scores_comparable"]]
    selected = min(
        comparable,
        key=lambda row: (
            row["p90_window_wer"] if row["p90_window_wer"] is not None else 999,
            row["aggregate_wer"] if row["aggregate_wer"] is not None else 999,
            row["chunk_ms"],
        ),
        default=None,
    )
    payload = {
        "split": args.split,
        "selection_rule": "lowest p90 window WER, then aggregate WER, then latency",
        "selected_chunk_ms": selected["chunk_ms"] if selected else None,
        "results": matrix,
    }
    summary = args.output_root / f"{args.split}-summary.json"
    summary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if selected else 2


if __name__ == "__main__":
    sys.exit(main())
