# terrain_down.ps1: hand the workstation back. Stops the terrain-s2 batch and pipeline (terrain_hpc.sh stop /
# pipeline-stop: finished tiles and steps are kept; 'start' / 'pipeline' resume them later), ends the keep-alive
# started by terrain_up.ps1, and shuts WSL down (this also detaches the data disk and frees WSL's memory).
#
# From the console (PowerShell) or over SSH:
#   powershell -NoProfile -File %USERPROFILE%\terrain_remote\terrain_down.ps1
#   ... -NoStop    keeps WSL running (only ends the keep-alive and the jobs)
param([switch]$NoStop)
$wsl = "$env:SystemRoot\System32\wsl.exe"
$distro = 'terrain'

$running = (& $wsl -l --running 2>$null) -replace "`0", '' | Select-String -SimpleMatch $distro
if ($running) {
    "bash ~/terrain/terrain_hpc.sh stop; bash ~/terrain/terrain_hpc.sh pipeline-stop`n" |
        & $wsl -d $distro --exec bash -c "tr -d '\r' | bash -ls" 2>&1 | ForEach-Object { "  $_" }
}
$k = Get-CimInstance Win32_Process -Filter "Name='wsl.exe'" |
    Where-Object { $_.CommandLine -like "*-d $distro --exec sleep infinity*" }
foreach ($p in @($k)) { Stop-Process -Id $p.ProcessId -Force; "keep-alive: stopped (pid $($p.ProcessId))" }
if (-not $NoStop) {
    & $wsl --shutdown
    'WSL: shut down (data disk detached)'
}
