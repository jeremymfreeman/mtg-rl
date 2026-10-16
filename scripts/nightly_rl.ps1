<#
Overnight training: resumes the multi-deck RL run until 06:45, then refreshes results/multi5_* (plots and copies
of metrics/evals). Task Scheduler runs it daily at 22:00 (registered by scripts/schedule_nightly.ps1).

    powershell -ExecutionPolicy Bypass -File scripts/nightly_rl.ps1 -DryRun   # report the checks and the command
    powershell -ExecutionPolicy Bypass -File scripts/nightly_rl.ps1 -Force    # start now, even outside 21:00-07:00

Skips (and says why in runs/logs/nightly.log) if a run is already going or it's outside the overnight window.
Training output goes to runs/logs/rl-multi5-<date>-<time>.log / .err; the PID is in runs/logs/rl-multi5.pid.
#>
param([switch]$DryRun, [switch]$Force)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$python = Join-Path $repo '.venv\Scripts\python.exe'
$logDir = Join-Path $repo 'runs\logs'
$pidFile = Join-Path $logDir 'rl-multi5.pid'
$runDir = 'runs/multi5/rl_vectors'
# Training decks: the 5 Standard decks, plus 22 decks from phase-rs's other feeds that played cleanly
# against Hard (no engine errors or timeouts, <=1 in 6 games at the game caps, <=100 s a game; runs/decks).
# Dropped after training on them: Legacy Izzet Delver and Vintage Doomsday (games hung past the timeout),
# Pioneer Rakdos Sacrifice and Modern Izzet Prowess (games looped inside the engine and grew workers past
# 3 GB; 8.5 GB in one case).
$decks = @(
    'Izzet Spellementals', 'Dimir Midrange', 'Boros Dragons', 'Dimir Excruciator', 'Mardu Discard',
    'Legacy: Doomsday', 'Legacy: Eldrazi', 'Legacy: Oops! All Spells',
    'Modern: Affinity', 'Modern: Esper Blink',
    'Pauper: Elves', 'Pauper: Grixis Affinity', 'Pauper: Madness Burn',
    'Pauper: Mono Red Madness', 'Pauper: Mono Red Rally', 'Pauper: White Aggro',
    'Pioneer: Abzan Greasefang', 'Pioneer: Azorius Control', 'Pioneer: Izzet Prowess',
    'Pioneer: Jeskai Lessons', 'Pioneer: Mono-Red Prowess', 'Starter: Azorius Flyers',
    'Starter: Green Stompy', 'Starter: Red Deck Wins', 'Starter: White Weenie',
    'Vintage: Dredge', 'Vintage: Sphere Shops')
$evalDecks = @('Mono-Green Landfall', 'Azorius Control', 'Izzet Spellementals')
$heldOut = @('Mono-Green Landfall', 'Azorius Control')
$stopAt = '06:45'  # the deadline is checked between iterations; an iteration plus its eval can add ~15 minutes
$maxHours = 9.0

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
$end = [datetime]::ParseExact("$($now.ToString('yyyy-MM-dd')) $stopAt", 'yyyy-MM-dd HH:mm', $null)
if ($now -ge $end) { $end = $end.AddDays(1) }
$hours = [math]::Min($maxHours, ($end - $now).TotalHours)
if (-not $Force -and $now.Hour -ge 7 -and $now.Hour -lt 21) {
    Say "skip: $($now.ToString('HH:mm')) is outside the overnight window (use -Force to run anyway)"
    if (-not $DryRun) { exit 0 }
}
if ($hours -lt 0.5) {
    Say "skip: less than 30 minutes left before $stopAt"
    if (-not $DryRun) { exit 0 }
}

$hoursArg = ([math]::Round($hours, 2)).ToString([Globalization.CultureInfo]::InvariantCulture)
$trainArgs = "scripts/train_rl.py --out $runDir --resume --hours $hoursArg --value-target lambda --pairing mirror " +
    "--decks $(Quote $decks) --eval-decks $(Quote $evalDecks) --eval-opponents Hard --eval-games 100 --eval-every 20 --slow-eval-every 20"
$stamp = Get-Date -Format 'yyyyMMdd-HHmm'  # a manual start and the 22:00 run can share a date
$out = Join-Path $logDir "rl-multi5-$stamp.log"
$err = Join-Path $logDir "rl-multi5-$stamp.err"
if ($DryRun) {
    Say "would run for $hoursArg h: python $trainArgs"
    exit 0
}

$startIter = (Get-Content "$runDir/state.json" -Raw | ConvertFrom-Json).iteration
Say "start: iteration $startIter, $hoursArg h, log $out"
$p = Start-Process -FilePath $python -ArgumentList $trainArgs -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $out -RedirectStandardError $err
$null = $p.Handle  # keep a handle so ExitCode is available after the process exits
$p.Id | Out-File -Encoding ascii $pidFile
$p.WaitForExit()
$endIter = (Get-Content "$runDir/state.json" -Raw | ConvertFrom-Json).iteration
Say "training exited with code $($p.ExitCode): iterations $startIter -> $endIter"

# Refresh the committed copies of this run's numbers and its plots (left uncommitted for review).
Copy-Item "$runDir/metrics.jsonl" 'results/multi5_rl_vectors_metrics.jsonl'
Copy-Item "$runDir/evals.jsonl" 'results/multi5_rl_vectors_evals.jsonl'
$plotArgs = "scripts/plot_results.py --run $runDir --calibration none --prefix multi5_ --opponent Hard --held-out $(Quote $heldOut)"
$plot = Start-Process -FilePath $python -ArgumentList $plotArgs -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
    -Wait -RedirectStandardOutput (Join-Path $logDir 'nightly-plots.log') -RedirectStandardError (Join-Path $logDir 'nightly-plots.err')
Say "plots refreshed (exit code $($plot.ExitCode))"
