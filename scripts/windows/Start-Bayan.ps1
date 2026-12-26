# Start the captioning stack in WSL and open the studio.
#   powershell -ExecutionPolicy Bypass -File scripts\windows\Start-Bayan.ps1
# Keep the window that opens running during the khutbah; Ctrl+C there stops it.

param(
    [string]$Distro = "Ubuntu-24.04",
    [string]$Checkout = "~/Islamic_transcription"
)

Start-Process wsl.exe -ArgumentList @(
    "--distribution", $Distro, "--cd", $Checkout, "--", "./scripts/windows/start_stack.sh"
)
# The API answers once Nemotron has loaded (about a minute after a cold start).
$deadline = (Get-Date).AddMinutes(5)
while ((Get-Date) -lt $deadline) {
    try {
        Invoke-WebRequest -Uri "http://localhost:8000/health" -UseBasicParsing -TimeoutSec 2 | Out-Null
        break
    } catch {
        Start-Sleep -Seconds 3
    }
}
Start-Process "http://localhost:8000"
