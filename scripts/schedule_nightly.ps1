<#
Register (or remove) the Task Scheduler task that runs scripts/nightly_rl.ps1 every day.

    powershell -ExecutionPolicy Bypass -File scripts/schedule_nightly.ps1             # daily at 22:00
    powershell -ExecutionPolicy Bypass -File scripts/schedule_nightly.ps1 -At 23:00
    powershell -ExecutionPolicy Bypass -File scripts/schedule_nightly.ps1 -Remove

Runs as the current user while logged on (locking the screen is fine; signing out or shutting down stops it).
If the PC was asleep at the start time, the task wakes it; if it was off, the task runs once the PC is back on,
and nightly_rl.ps1 skips the night if that's outside 21:00-07:00.
#>
param([string]$At = '22:00', [switch]$Remove)

$ErrorActionPreference = 'Stop'
$name = 'mtg-rl nightly training'
if ($Remove) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false
    Write-Output "removed '$name'"
    return
}
$repo = Split-Path -Parent $PSScriptRoot
$script = Join-Path $PSScriptRoot 'nightly_rl.ps1'
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -WorkingDirectory $repo `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`""
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 11)
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
    -Description "Resumes the mtg-rl multi-deck RL run overnight ($repo\scripts\nightly_rl.ps1)" -Force | Out-Null
$info = Get-ScheduledTaskInfo -TaskName $name
Write-Output "registered '$name': daily at $At, next run $($info.NextRunTime)"
