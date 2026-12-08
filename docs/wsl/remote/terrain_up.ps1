# terrain_up.ps1: make the workstation ready for remote (SSH) work on terrain-s2.
#
# 1. Attaches the data disk (E:\WSL\terrain_data.vhdx -> /mnt/wsl/terrain_data) if it is not attached: the logon task
#    "WSL terrain_data disk" runs only for an interactive logon, so it does not run over SSH.
# 2. Starts a keep-alive (wsl.exe -d terrain --exec sleep infinity) outside the SSH session, through WMI, so the
#    distro, and the batches running in it, outlive the SSH connection: Windows OpenSSH ends a session's processes on
#    disconnect, and WSL stops a distro when no wsl.exe is attached to it.
#
# Bring everything down with terrain_down.ps1. Run from an elevated session (an SSH session of an administrator is).
#   ssh hpc "powershell -NoProfile -File %USERPROFILE%\terrain_remote\terrain_up.ps1"
$ErrorActionPreference = 'Stop'
$wsl = "$env:SystemRoot\System32\wsl.exe"
$vhd = 'E:\WSL\terrain_data.vhdx'
$distro = 'terrain'

function Get-KeepAlive {
    Get-CimInstance Win32_Process -Filter "Name='wsl.exe'" |
        Where-Object { $_.CommandLine -like "*-d $distro --exec sleep infinity*" }
}

$k = Get-KeepAlive
if (-not $k) {
    $cmd = "`"$wsl`" -d $distro --exec sleep infinity"
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd }
    if ($r.ReturnValue -ne 0) { throw "could not start the keep-alive (Win32_Process.Create returned $($r.ReturnValue))" }
    Start-Sleep -Seconds 5
    $k = Get-KeepAlive
}
if (-not $k) { throw 'the keep-alive did not stay up' }
"keep-alive: running (pid $(@($k)[0].ProcessId))"

$mounted = & $wsl -d $distro --exec test -d /mnt/wsl/terrain_data/runs_c; $ok = ($LASTEXITCODE -eq 0)
if (-not $ok) {
    & $wsl --mount --vhd $vhd --name terrain_data | Out-Null
    & $wsl -d $distro --exec test -d /mnt/wsl/terrain_data/runs_c
    if ($LASTEXITCODE -ne 0) { throw "data disk not attached: wsl --mount --vhd $vhd --name terrain_data failed" }
    'data disk: attached now'
} else {
    'data disk: attached'
}
