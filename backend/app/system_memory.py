"""Free memory on the venue Mac, for the readiness check.

The speech stack needs roughly 7 GB while a Verified session runs (Cohere
~4.5 GB, Nemotron, Hy-MT, the API). On a 16 GB Mac with other apps open,
macOS starts swapping and Nemotron misses its real-time deadline: the stream
stalls and captions arrive late. Measured on 2026-10-19 with Codex, ChatGPT,
Zoom and several Claude windows open, 3 of 4 test khutbahs stalled.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time

_cache: tuple[float, dict | None] | None = None


def memory_status() -> dict | None:
    """Available and swap-used gigabytes (macOS only; cached for 10 s)."""

    global _cache
    if sys.platform != "darwin":
        return None
    if _cache is not None and time.monotonic() - _cache[0] < 10:
        return _cache[1]
    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
        page = int(re.search(r"page size of (\d+) bytes", vm).group(1))

        def pages(label: str) -> int:
            match = re.search(rf"{label}:\s+(\d+)", vm)
            return int(match.group(1)) if match else 0

        available = (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative")
                     + pages("Pages purgeable")) * page
        swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=2).stdout
        used = re.search(r"used = ([\d.]+)M", swap)
        status = {
            "available_gb": round(available / 1024**3, 1),
            "swap_used_gb": round(float(used.group(1)) / 1024, 1) if used else 0.0,
        }
    except Exception:
        status = None
    _cache = (time.monotonic(), status)
    return status
