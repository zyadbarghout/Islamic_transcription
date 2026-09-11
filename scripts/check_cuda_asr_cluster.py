#!/usr/bin/env python3
"""Fail-fast CUDA capability check for the optional Nemotron fine-tune."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def nvidia_smi() -> list[dict[str, object]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return [{"error": f"nvidia-smi unavailable: {type(exc).__name__}"}]
    rows = []
    for line in output.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) != 5:
            continue
        rows.append(
            {
                "index": int(fields[0]),
                "name": fields[1],
                "memory_total_mib": int(fields[2]),
                "driver_version": fields[3],
                "compute_capability": fields[4],
            }
        )
    return rows


def torch_status() -> dict[str, object]:
    try:
        import torch
    except ImportError:
        return {"installed": False, "cuda_available": False}
    available = bool(torch.cuda.is_available())
    devices = []
    if available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "memory_total_mib": round(properties.total_memory / 1024**2),
                    "compute_capability": f"{properties.major}.{properties.minor}",
                }
            )
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_available": available,
        "cuda_version": torch.version.cuda,
        "bf16_supported": bool(
            available
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        ),
        "devices": devices,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimum-vram-gib", type=float, default=16)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--require-ready",
        action="store_true",
        help="Exit non-zero unless PyTorch CUDA and the requested VRAM are available",
    )
    args = parser.parse_args()
    torch = torch_status()
    gpus = nvidia_smi()
    largest_mib = max(
        (
            int(row.get("memory_total_mib", 0))
            for row in gpus
            if "error" not in row
        ),
        default=0,
    )
    ready = bool(
        torch.get("cuda_available")
        and largest_mib >= args.minimum_vram_gib * 1024
    )
    payload = {
        "ready": ready,
        "minimum_vram_gib": args.minimum_vram_gib,
        "nvidia_smi": gpus,
        "torch": torch,
    }
    rendered = json.dumps(payload, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 2 if args.require_ready and not ready else 0


if __name__ == "__main__":
    raise SystemExit(main())
