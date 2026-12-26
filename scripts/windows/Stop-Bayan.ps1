# Stop Bayān: every service and model, so no port listens. The counterpart of
# Start-Bayan.ps1 (the Mac uses the Bayān app or scripts/bayan.sh stop).
#   powershell -ExecutionPolicy Bypass -File scripts\windows\Stop-Bayan.ps1
# Linux keeps some memory cached afterwards. -ShutdownLinux frees it, but also
# ends everything else you have open in that WSL distribution.

param(
    [string]$Distro = "Ubuntu-24.04",
    [string]$Checkout = "~/Islamic_transcription",
    [switch]$ShutdownLinux
)

wsl.exe --distribution $Distro --cd $Checkout -- ./scripts/windows/stop_stack.sh
if ($ShutdownLinux) { wsl.exe --terminate $Distro | Out-Null }
Write-Host "Bayān stopped. Nothing is running or listening."
