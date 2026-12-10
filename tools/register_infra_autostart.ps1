# Register the Task Scheduler task "Multimode infra autostart" (run once, in an ELEVATED PowerShell):
#
#     pwsh -File C:\python\multimode_expts\tools\register_infra_autostart.ps1
#
# At Windows startup (1 min delay), as slab, without a logon (S4U: no stored password), it runs
#     uv run python -m job_server.infra up --retries 5 --retry-wait 120
# in the main checkout: nameserver, board daemon check, job server, worker (docs/infra_boot.md).
# Output: C:\python\infra_logs\autostart.log. Pippin has no auto-logon, so a logon trigger would
# not start anything after a crash or an update restart; that is why this is a startup task.
# Registering an S4U task needs admin rights; running it later does not.

$ErrorActionPreference = 'Stop'
$repo = 'C:\python\multimode_expts'
$uv = 'C:\Users\slab\.local\bin\uv.exe'
$log = 'C:\python\infra_logs\autostart.log'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

$cmd = "set PYTHONUTF8=1&& echo ===== %DATE% %TIME% >> $log && $uv run python -m job_server.infra up --retries 5 --retry-wait 120 >> $log 2>&1"
$action = New-ScheduledTaskAction -Execute 'C:\Windows\System32\conhost.exe' -Argument "--headless cmd.exe /c $cmd" -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -AtStartup
$trigger.Delay = 'PT1M'
$principal = New-ScheduledTaskPrincipal -UserId 'pippin-meas\slab' -LogonType S4U -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 1) -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable

Register-ScheduledTask -TaskName 'Multimode infra autostart' -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Force `
    -Description 'Start the measurement infrastructure at boot (docs/infra_boot.md). Log: C:\python\infra_logs\autostart.log' | Out-Null
Get-ScheduledTask -TaskName 'Multimode infra autostart' | Select-Object TaskName, State
