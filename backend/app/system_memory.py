"""Free memory on the captioning machine, for the readiness check.

The speech stack needs roughly 5 GB while a Verified session runs (Cohere
~2.5 GB at 8 bits on a Mac, Nemotron, Hy-MT, the API), plus ~2.3 GB with
spoken translation. On a 16 GB Mac with other apps open,
macOS starts swapping and Nemotron misses its real-time deadline: the stream
stalls and captions arrive late. Measured on 2026-10-19 with Codex, ChatGPT,
Zoom and several Claude windows open, 3 of 4 test khutbahs stalled.

On the Windows PC (WSL2 + CUDA) the models live in the graphics card's own
memory, so the GPU's free memory is reported too and system RAM matters less.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time

_cache: tuple[float, dict | None] | None = None


def _macos() -> dict:
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
    page = int(re.search(r"page size of (\d+) bytes", vm).group(1))

    def pages(label: str) -> int:
        match = re.search(rf"{label}:\s+(\d+)", vm)
        return int(match.group(1)) if match else 0

    available = (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative")
                 + pages("Pages purgeable")) * page
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=2).stdout
    used = re.search(r"used = ([\d.]+)M", swap)
    return {
        "available_gb": round(available / 1024**3, 1),
        "swap_used_gb": round(float(used.group(1)) / 1024, 1) if used else 0.0,
    }


def _linux() -> dict:
    values: dict[str, int] = {}
    with open("/proc/meminfo", encoding="ascii") as source:
        for line in source:
            name, _, rest = line.partition(":")
            values[name] = int(rest.split()[0])  # kB
    swap_used = values.get("SwapTotal", 0) - values.get("SwapFree", 0)
    return {
        "available_gb": round(values.get("MemAvailable", 0) / 1024**2, 1),
        "swap_used_gb": round(swap_used / 1024**2, 1),
    }


def _windows() -> dict:
    import win32api

    # Windows reports committed memory, not swap in use, so swap stays 0 here.
    available = win32api.GlobalMemoryStatusEx()["AvailPhys"]
    return {"available_gb": round(available / 1024**3, 1), "swap_used_gb": 0.0}


def _gpu() -> dict:
    """Free and total memory of the first NVIDIA GPU, or nothing without one."""

    smi = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if sys.platform == "linux" else None)
    if not smi:
        return {}
    output = subprocess.run(
        [smi, "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=3,
    ).stdout.strip().splitlines()
    if not output:
        return {}
    free, total = (float(value) for value in output[0].split(","))
    return {"gpu_free_gb": round(free / 1024, 1), "gpu_total_gb": round(total / 1024, 1)}


def memory_status() -> dict | None:
    """Available and swap-used gigabytes, plus GPU memory when present (cached for 10 s)."""

    global _cache
    if _cache is not None and time.monotonic() - _cache[0] < 10:
        return _cache[1]
    try:
        if sys.platform == "darwin":
            status = _macos()
        elif sys.platform == "linux":
            status = _linux()
            try:
                status.update(_gpu())
            except Exception:
                pass
        elif sys.platform == "win32":
            status = _windows()
        else:
            status = None
    except Exception:
        status = None
    _cache = (time.monotonic(), status)
    return status
