# terrain_status.ps1: one look at the workstation for remote work: who is logged on, the keep-alive, WSL, the data
# disk (free space), memory, the GPU, and terrain_hpc.sh's batch and pipeline status.
#   ssh hpc "powershell -NoProfile -File %USERPROFILE%\terrain_remote\terrain_status.ps1"
$wsl = "$env:SystemRoot\System32\wsl.exe"
$distro = 'terrain'

$users = (query user 2>$null) | Select-Object -Skip 1 | ForEach-Object { ($_ -replace '^\s*>?', '' -split '\s+')[0..2] -join ' ' }
"logged on: $(if ($users) { $users -join '; ' } else { 'nobody' })"
$k = Get-CimInstance Win32_Process -Filter "Name='wsl.exe'" |
    Where-Object { $_.CommandLine -like "*-d $distro --exec sleep infinity*" }
"keep-alive: $(if ($k) { "running (pid $(@($k)[0].ProcessId), since $(@($k)[0].CreationDate))" } else { 'not running' })"
$running = (& $wsl -l --running 2>$null) -replace "`0", '' | Select-String -SimpleMatch $distro
if (-not $running) { 'WSL terrain: stopped'; exit 0 }
'WSL terrain: running'
# the Linux part goes on stdin (as an argument, Windows PowerShell 5.1 breaks its quotes); CRs stripped in WSL
$sh = @'
if [ -d /mnt/wsl/terrain_data/runs_c ]; then df -h /mnt/wsl/terrain_data | awk 'NR==2 {print "data disk: attached, " $4 " free of " $2 " (" $5 " used)"}'
else echo "data disk: NOT attached"; fi
free -g | awk 'NR==2 {print "WSL memory: " $3 " GB used of " $2 " GB"}'
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/GPU: /'
pgrep -af 'stage_a.py|stage_b.py|run_tiles.py|pipeline.py|reconcile_catchments.py' | grep -v pgrep | cut -c1-150 | sed 's/^/job: /'
bash ~/terrain/terrain_hpc.sh status 2>&1 | head -15 | sed 's/^/  /'
bash ~/terrain/terrain_hpc.sh pipeline-status 2>&1 | head -8 | sed 's/^/  /'
'@
($sh -replace "`r", '') + "`n" | & $wsl -d $distro --exec bash -c "tr -d '\r' | bash -ls"
