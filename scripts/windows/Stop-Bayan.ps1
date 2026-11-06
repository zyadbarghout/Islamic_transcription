# Stop Bayān: every service and model, then the Linux VM, so no port listens
# and no memory stays held. The counterpart of Start-Bayan.ps1 (the Mac uses
# the Bayān app or scripts/bayan.sh stop).
#   powershell -ExecutionPolicy Bypass -File scripts\windows\Stop-Bayan.ps1

param(
    [string]$Distro = "Ubuntu-24.04",
    [string]$Checkout = "~/Islamic_transcription"
)

wsl.exe --distribution $Distro --cd $Checkout -- ./scripts/windows/stop_stack.sh
# The VM keeps the models' memory cached after the processes end; this frees
# it. Bayān's distribution only: other WSL distributions keep running.
wsl.exe --terminate $Distro | Out-Null
Write-Host "Bayān stopped. Nothing is running or listening."
