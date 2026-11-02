"""Keep the Mac awake while audio capture is connected.

On battery macOS idle-sleeps after a few minutes without input and turns the
display off, which also throttles the studio's browser tab. A sleeping Mac
stops recognition mid-khutbah. While any capture is connected the API holds
``caffeinate -di`` (no idle sleep, display on). ``-w`` ties it to the API
process, so it ends even if the API is killed. Closing the lid on battery
still sleeps the Mac; nothing in software prevents that.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys


class KeepAwake:
    def __init__(self) -> None:
        self._holders = 0
        self._process: subprocess.Popen | None = None

    @property
    def active(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def hold(self) -> None:
        self._holders += 1
        if self._holders == 1:
            self._start()

    def release(self) -> None:
        self._holders = max(0, self._holders - 1)
        if self._holders == 0:
            self._stop()

    def _start(self) -> None:
        if sys.platform != "darwin" or shutil.which("caffeinate") is None:
            return
        self._process = subprocess.Popen(
            ["caffeinate", "-di", "-w", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()


keep_awake = KeepAwake()
