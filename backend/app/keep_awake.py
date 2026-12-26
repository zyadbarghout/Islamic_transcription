"""Keep the computer awake while audio capture is connected.

On battery macOS idle-sleeps after a few minutes without input and turns the
display off, which also throttles the studio's browser tab. A sleeping
computer stops recognition mid-khutbah. While any capture is connected the
API holds a keep-awake request (no idle sleep, display on):

- Mac: ``caffeinate -di``. ``-w`` ties it to the API process, so it ends even
  if the API is killed. Closing the lid on battery still sleeps the Mac;
  nothing in software prevents that.
- Windows PC (the API runs in WSL2, or natively in the CPU rehearsal mode):
  sleep is Windows' decision, so a small PowerShell process asks Windows itself
  (SetThreadExecutionState). It waits on a pipe from the API and exits when
  that closes, so it also ends with the API.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

# ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED, held until the
# API closes standard input.
WINDOWS_KEEP_AWAKE = (
    "$k = Add-Type -Name Power -Namespace Bayan -PassThru -MemberDefinition "
    "'[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint flags);'; "
    "[void]$k::SetThreadExecutionState([uint32]'0x80000003'); "
    "[void][Console]::In.ReadToEnd()"
)


def _wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def keep_awake_command() -> list[str] | None:
    if sys.platform == "darwin":
        if shutil.which("caffeinate") is None:
            return None
        return ["caffeinate", "-di", "-w", str(os.getpid())]
    if sys.platform == "win32" or (sys.platform.startswith("linux") and _wsl()):
        powershell = shutil.which("powershell.exe")
        if powershell is None:
            return None
        return [powershell, "-NoProfile", "-NonInteractive", "-Command", WINDOWS_KEEP_AWAKE]
    return None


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
        command = keep_awake_command()
        if command is None:
            return
        try:
            self._process = subprocess.Popen(
                command,
                # Windows: the PowerShell helper holds the request until this
                # pipe closes. Mac: caffeinate ignores it.
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            self._process = None

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.stdin is not None:
            process.stdin.close()
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()


keep_awake = KeepAwake()
