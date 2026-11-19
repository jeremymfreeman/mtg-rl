<#
Overnight training: resumes the multi-deck RL run until 06:45, then refreshes results/multi5_* (plots and copies
of metrics/evals). Task Scheduler runs it daily at 22:00 (registered by scripts/schedule_nightly.ps1).

    powershell -ExecutionPolicy Bypass -File scripts/nightly_rl.ps1 -DryRun   # report the checks and the command
    powershell -ExecutionPolicy Bypass -File scripts/nightly_rl.ps1 -Force    # start now, even outside 21:00-07:00
    powershell -ExecutionPolicy Bypass -File scripts/nightly_rl.ps1 -Force -MaxHours 18  # from daytime to 06:45
    powershell -ExecutionPolicy Bypass -File scripts/nightly_rl.ps1 -Force -MaxHours 20 -StopAt 20:00  # to 8 pm
    powershell -ExecutionPolicy Bypass -File scripts/nightly_rl.ps1 -Force -MaxHours 168 -StopAt none  # until stopped
    powershell -ExecutionPolicy Bypass -File scripts/nightly_rl.ps1 -Force -Extra scripts/multi5_search.args  # a branch

-Extra names a second arguments file read after scripts/multi5.args, for a branch of the run with other settings:
its --out is the branch's directory (seeded from the main run by hand: state.json, latest.pt, optimizer.pt,
metrics.jsonl, evals.jsonl). results/multi5_* is only refreshed from the main run.

A run ends at -StopAt (default 06:45; 'none' for no clock deadline) and is capped at -MaxHours (default 9). To stop a
run early, end the training process tree (taskkill /T /F /PID <pid in runs/logs/rl-multi5.pid>): the run resumes from
its last saved iteration, and this script still refreshes the results. A 9-hour daytime start would still be
going at 22:00, so the scheduled run skips, and would end hours before 06:45; raise the cap to train straight through
the night.
Skips (and says why in runs/logs/nightly.log) if a run is already going or it's outside the overnight window.
Training output goes to runs/logs/rl-multi5-<date>-<time>.log / .err; the PID is in runs/logs/rl-multi5.pid.
#>
param([switch]$DryRun, [switch]$Force, [double]$MaxHours = 9.0, [string]$StopAt = '06:45', [string]$Extra = '')

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$python = Join-Path $repo '.venv\Scripts\python.exe'
$logDir = Join-Path $repo 'runs\logs'
$pidFile = Join-Path $logDir 'rl-multi5.pid'
$mainDir = 'runs/multi5/rl_vectors'  # --out in scripts/multi5.args
$runDir = $mainDir
if ($Extra) {
    $lines = @(Get-Content $Extra)
    $at = [array]::IndexOf($lines, '--out')
    if ($at -ge 0) { $runDir = $lines[$at + 1] }
}
# The run's arguments are in scripts/multi5.args (one per line), so any OS can start it the same way. Its
# training decks are in curriculum order: the run trains two at a time until each wins ~70% against Hard
# (mtgrl/curriculum.py). The 5 Standard decks first, then 22 decks from phase-rs's other feeds, each group
# from the highest recent win rate against Hard to the lowest (runs/decks/curriculum_order.json).
# Left out for hanging or looping inside the engine: Legacy Izzet Delver, Vintage Doomsday, Pioneer Rakdos
# Sacrifice, Modern Izzet Prowess.
$heldOut = @('Mono-Green Landfall', 'Azorius Control')  # eval decks the run never trains on
New-Item -ItemType Directory -Force $logDir | Out-Null
# -StopAt: the deadline is checked between iterations; an iteration plus its eval can add ~15 minutes

function Say([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $(if ($DryRun) { '[dry run] ' })$msg"
    Add-Content -Path (Join-Path $logDir 'nightly.log') -Value $line
    Write-Output $line
}
function Quote([string[]]$items) { ($items | ForEach-Object { '"' + $_ + '"' }) -join ' ' }

# Already running (started by hand, or last night's run still going)?
if (Test-Path $pidFile) {
    $prev = Get-Process -Id ([int](Get-Content $pidFile -TotalCount 1)) -ErrorAction SilentlyContinue
    if ($prev -and $prev.ProcessName -eq 'python') {
        Say "skip: a run is already going (pid $($prev.Id))"
        if (-not $DryRun) { exit 0 }
    }
}

$now = Get-Date
$hours = $MaxHours
if ($StopAt -ne 'none') {
    $end = [datetime]::ParseExact("$($now.ToString('yyyy-MM-dd')) $StopAt", 'yyyy-MM-dd HH:mm', $null)
    if ($now -ge $end) { $end = $end.AddDays(1) }
    $hours = [math]::Min($MaxHours, ($end - $now).TotalHours)
}
if (-not $Force -and $now.Hour -ge 7 -and $now.Hour -lt 21) {
    Say "skip: $($now.ToString('HH:mm')) is outside the overnight window (use -Force to run anyway)"
    if (-not $DryRun) { exit 0 }
}
if ($hours -lt 0.5) {
    Say "skip: less than 30 minutes left before $StopAt"
    if (-not $DryRun) { exit 0 }
}

$hoursArg = ([math]::Round($hours, 2)).ToString([Globalization.CultureInfo]::InvariantCulture)
$trainArgs = "scripts/train_rl.py @scripts/multi5.args $(if ($Extra) { "@$Extra " })--resume --hours $hoursArg"
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'  # a manual start and the 22:00 run can share a date
$out = Join-Path $logDir "rl-multi5-$stamp.log"
$err = Join-Path $logDir "rl-multi5-$stamp.err"
if ($DryRun) {
    Say "would run for $hoursArg h: python $trainArgs"
    exit 0
}

$startIter = (Get-Content "$runDir/state.json" -Raw | ConvertFrom-Json).iteration
Say "start: $runDir, iteration $startIter, $hoursArg h, log $out"
$p = Start-Process -FilePath $python -ArgumentList $trainArgs -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $out -RedirectStandardError $err
$null = $p.Handle  # keep a handle so ExitCode is available after the process exits
$p.Id | Out-File -Encoding ascii $pidFile
$p.WaitForExit()
$endIter = (Get-Content "$runDir/state.json" -Raw | ConvertFrom-Json).iteration
Say "training exited with code $($p.ExitCode): iterations $startIter -> $endIter"

if ($runDir -ne $mainDir) {
    Say "results/multi5_* not refreshed: $runDir is a branch of the run"
    exit 0
}
# Refresh the committed copies of this run's numbers and its plots (left uncommitted for review).
Copy-Item "$runDir/metrics.jsonl" 'results/multi5_rl_vectors_metrics.jsonl'
Copy-Item "$runDir/evals.jsonl" 'results/multi5_rl_vectors_evals.jsonl'
$plotArgs = "scripts/plot_results.py --run $runDir --calibration none --prefix multi5_ --opponent Hard --held-out $(Quote $heldOut)"
$plot = Start-Process -FilePath $python -ArgumentList $plotArgs -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
    -Wait -RedirectStandardOutput (Join-Path $logDir 'nightly-plots.log') -RedirectStandardError (Join-Path $logDir 'nightly-plots.err')
Say "plots refreshed (exit code $($plot.ExitCode))"
