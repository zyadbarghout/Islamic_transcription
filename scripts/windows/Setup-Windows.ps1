# One-time Windows setup for the captioning PC. Run in an elevated PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\windows\Setup-Windows.ps1
#
# - Installs WSL2 with Ubuntu 24.04 (a reboot may be needed the first time).
# - Gives WSL 12 GB of the 16 GB RAM (the default is half) and mirrored
#   networking, so phones on the venue network reach the studio on the PC's
#   own address.
# - Opens the studio ports 8000 (http) and 8443 (https) on private networks,
#   in the Windows firewall and in the Hyper-V firewall that guards WSL.

#Requires -RunAsAdministrator
$ErrorActionPreference = "Stop"
$Distro = "Ubuntu-24.04"
$Ports = @(8000, 8443)

Write-Host "==> WSL2 and $Distro"
$installed = (wsl.exe --list --quiet 2>$null) -replace "`0", "" | Where-Object { $_ -eq $Distro }
if (-not $installed) {
    wsl.exe --install --distribution $Distro
    Write-Host "If Windows asks for a reboot, reboot, open '$Distro' once to create your Linux user, then run this script again."
} else {
    Write-Host "$Distro is installed."
}
wsl.exe --update

Write-Host "==> WSL settings ($env:USERPROFILE\.wslconfig)"
$config = @"
[wsl2]
memory=12GB
swap=8GB
networkingMode=mirrored

[experimental]
hostAddressLoopback=true
"@
$path = Join-Path $env:USERPROFILE ".wslconfig"
if (Test-Path $path) {
    Copy-Item $path "$path.bak" -Force
    Write-Host "Saved the previous file as .wslconfig.bak"
}
Set-Content -Path $path -Value $config -Encoding ascii

Write-Host "==> Firewall: studio ports $($Ports -join ', ') on private networks"
if (-not (Get-NetFirewallRule -DisplayName "Bayan captions" -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName "Bayan captions" -Direction Inbound -Protocol TCP `
        -LocalPort $Ports -Action Allow -Profile Private | Out-Null
}
# WSL's VM creator id; mirrored networking filters inbound traffic here too.
$wslVm = "{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}"
if (Get-Command New-NetFirewallHyperVRule -ErrorAction SilentlyContinue) {
    if (-not (Get-NetFirewallHyperVRule -Name "BayanCaptions" -ErrorAction SilentlyContinue)) {
        New-NetFirewallHyperVRule -Name "BayanCaptions" -DisplayName "Bayan captions (WSL)" `
            -Direction Inbound -VMCreatorId $wslVm -Protocol TCP -LocalPorts $Ports | Out-Null
    }
}

Write-Host "==> Desktop shortcuts: Start Bayān, Stop Bayān (nothing starts with Windows)"
$shell = New-Object -ComObject WScript.Shell
$desktop = [Environment]::GetFolderPath("Desktop")
foreach ($item in @(@{ Name = "Start Bayān"; Script = "Start-Bayan.ps1" }, @{ Name = "Stop Bayān"; Script = "Stop-Bayan.ps1" })) {
    if (-not (Test-Path (Join-Path $PSScriptRoot $item.Script))) {
        Write-Host "$($item.Script) is not next to this script; run it from the repository's scripts\windows to get the shortcuts."
        continue
    }
    $link = $shell.CreateShortcut((Join-Path $desktop "$($item.Name).lnk"))
    $link.TargetPath = "powershell.exe"
    $link.Arguments = "-ExecutionPolicy Bypass -File `"$PSScriptRoot\$($item.Script)`""
    $link.WorkingDirectory = $PSScriptRoot
    $link.Save()
}

wsl.exe --shutdown
Write-Host ""
Write-Host "Done. Set the venue Wi-Fi to a Private network in Windows settings so the firewall rule applies."
Write-Host "Next: open $Distro and follow docs/windows.md from step 3."
