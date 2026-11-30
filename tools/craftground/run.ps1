# GOAP CraftGround runner. Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File tools\craftground\run.ps1 -Mode warmup [-Passes 10]
#   ... -Mode train -Workers 4 -Hours 4      (detached echo-w<i> containers, restart on failure)
#   ... -Mode stop | -Mode report
# -Out is the results folder (default build\craftground\out). Its predictor-state folder, when present,
# is mounted read-only at /state and seeds every warmup and train run.
# warmup passes run one after another; pass N starts from the state pass N-1 saved in out\predictor-state.
# Every state is copied to out\predictor-state-backups before it can be overwritten; nothing is deleted here.
# -Explore and -ModelWeight set the Tune knobs explore and modelWeight for train and warmup (default 0 = off).
# compare: off vs on arm of the hunt model with fixed knobs (default Tune defaults, or -Knobs best = best results row),
# explore 0, no hunt logging, same predictor state and layouts per evaluation, arms alternated. Needs out\echo-hunt-model.json.
# Writes out\compare-<timestamp>.jsonl and prints per-scenario and overall differences. Never touches results-*.jsonl.
# -Prey (any mode): adds the scripted prey scenarios (dense_forest, sparse_forest, open_field, cave, cave_system);
# state lives in out\predictor-state-prey instead. Every -Prey run uses out\prey-best.json when it exists (else defaults).
# -TunePrey (implies -Prey, -Mode train only): holds the hunter fixed (best results row, else Tune defaults) and searches
# the prey bot's knobs. Rows go to out\prey-results-<worker>.jsonl; the best bot replaces out\prey-best.json only if it
# beats the saved bot on the same seeds. Workers are named echo-tp<i>, so they never clash with a hunter train.
# -Long (implies -Prey): adds the 10-minute long_session prey scenario (train.py LONG=1). Slow: use few workers.
# -AutoScale (train only, not with -NoWait): -Workers is the start count; every 30 s the CPU/GPU temperature (LibreHardwareMonitor
#   localhost:8085, nvidia-smi fallback) adds workers up to -MaxWorkers when cool, removes one at 78 C and stops all at 85 C.
#   Ctrl+C stops the scaling and this report only; training containers keep running without temperature protection.
# -Mods: folder mounted read-only at /input instead of build\craftground\mods (e.g. a copy with a fresh jar).
param(
    [Parameter(Mandatory)][ValidateSet('warmup', 'train', 'stop', 'report', 'compare')][string]$Mode,
    [int]$Workers = 4,
    [double]$Hours = 4,
    [int]$Passes = 10,
    [int]$Runs = 20,
    [ValidateSet('default', 'best')][string]$Knobs = 'default',
    [double]$Explore = 0,
    [double]$ModelWeight = 0,
    [switch]$Prey,
    [switch]$TunePrey,
    [switch]$Long,
    [string]$Out,
    [string]$Mods,
    [switch]$NoWait,
    [switch]$AutoScale,
    [int]$MaxWorkers = 6
)
if ($Mode -eq 'compare' -and -not $PSBoundParameters.ContainsKey('ModelWeight')) { $ModelWeight = 0.3 }
if ($AutoScale -and $Mode -ne 'train') { throw '-AutoScale works only with -Mode train' }
if ($AutoScale -and $NoWait) { throw '-AutoScale keeps scaling until the deadline, so it cannot be combined with -NoWait' }
if ($AutoScale -and ($MaxWorkers -lt 1 -or $Workers -lt 1 -or $Workers -gt $MaxWorkers)) { throw '-AutoScale needs 1 <= -Workers <= -MaxWorkers' }
$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 leaves $PSScriptRoot empty inside param defaults under -File, so default it here.
if (-not $Out) { $Out = Join-Path $PSScriptRoot '..\..\build\craftground\out' }
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$image = 'last-native-craftground'
$stopFlag = "$root\build\craftground\stop.flag"
$command = 'sh /echo/entrypoint.sh xvfb-run -a python -u /echo/train.py'
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
if ($TunePrey) { $Prey = $true; if ($Mode -ne 'train') { throw '-TunePrey runs with -Mode train' } }
if ($Long) { $Prey = $true }
# -Prey: scripted prey agent (train.py PREY=1), with its own predictor state so predictor-state is never touched
$stateDir = if ($Prey) { 'predictor-state-prey' } else { 'predictor-state' }
$modsDir = if ($Mods) { (Resolve-Path $Mods).Path } else { "$root\build\craftground\mods" }

function Start-Goap([string]$name, [string[]]$envVars, [string[]]$extra) {
    $dockerArgs = @('run', '-d', '--name', $name, '--init', '-e', 'ALSOFT_DRIVERS=null')
    foreach ($e in $envVars) { $dockerArgs += @('-e', $e) }
    $dockerArgs += @('-v', "${modsDir}:/input:ro", '-v', "$root\tools\craftground:/echo:ro", '-v', "${Out}:/out")
    if (Test-Path "$Out\$stateDir") { $dockerArgs += @('-v', "$Out\${stateDir}:/state:ro") }
    # AGENT=human reads sim2real/human_model.json, which sits beside craftground under tools
    if (Test-Path "$root\tools\sim2real") { $dockerArgs += @('-v', "$root\tools\sim2real:/sim2real:ro") }
    $dockerArgs += $extra
    $dockerArgs += @('--entrypoint', 'sh', $image, '-c', $command)
    docker @dockerArgs | Out-Null
}

function Get-GoapEnv([int]$worker, [string]$mode, [string]$hoursText = "$Hours") {
    $envVars = @("WORKER=$worker", "HOURS=$hoursText", "MODE=$mode", "EXPLORE=$Explore", "MODEL_WEIGHT=$ModelWeight",
        "RUNS=$Runs", "KNOBS_SOURCE=$Knobs", "ECHO_MOA_DIR=/out/moa/worker-$worker")  # private MOA log per worker, kept with the results
    # the model file lives in the results folder, which is mounted at /out; only read when the weight is on
    if ($ModelWeight -ne 0) { $envVars += 'ECHO_HUNT_MODEL=/out/echo-hunt-model.json' }
    if ($Prey) { $envVars += 'PREY=1' }
    if ($TunePrey) { $envVars += 'TUNE_PREY=1' }
    if ($Long) { $envVars += 'LONG=1' }
    foreach ($v in 'BOT_MOVE', 'AGENT', 'RECORD_TRACE', 'SCORED', 'GEAR') { $x = [Environment]::GetEnvironmentVariable($v); if ($x) { $envVars += "$v=$x" } }
    return ,$envVars
}

function Remove-Goap([string]$name) {
    $ids = @(docker ps -aq --filter "name=^$name$")
    if ($ids.Count) { docker rm -f @ids | Out-Null }
}

function Save-Log([string]$name) {
    $ErrorActionPreference = 'Continue'  # 5.1: stderr from docker logs would otherwise end the whole run
    if (-not @(docker ps -aq --filter "name=^$name$").Count) { return }
    $dir = Join-Path $Out 'logs'; New-Item -ItemType Directory -Force -Path $dir | Out-Null
    docker logs $name 2>$null | Set-Content -Encoding utf8 (Join-Path $dir "$name-$(Get-Date -Format 'yyyyMMdd-HHmmss').log")
}

function Read-Temp($v) {
    $m = [regex]::Match([string]$v, '^\s*(-?\d+(?:[.,]\d+)?)')
    if ($m.Success) { [double]::Parse($m.Groups[1].Value.Replace(',', '.'), [Globalization.CultureInfo]::InvariantCulture) }
}

function Get-Sensor($tree, [string]$hw, [string]$sensor) {
    foreach ($h in @($tree.Children[0].Children)) { if ($h.Text -match $hw) { foreach ($g in @($h.Children)) { if ($g.Text -eq 'Temperatures') { foreach ($s in @($g.Children)) { if ($s.Text -eq $sensor) { return $s.Value } } } } } }
}

function Get-Temps {
    $cpu = $null; $gpu = $null
    try { $tree = Invoke-RestMethod 'http://localhost:8085/data.json' -TimeoutSec 5; $cpu = Read-Temp (Get-Sensor $tree 'Intel|AMD Ryzen' 'CPU Package'); $gpu = Read-Temp (Get-Sensor $tree 'NVIDIA|Radeon' 'GPU Core') } catch { }
    if ($null -eq $gpu) { try { $gpu = Read-Temp (@(& nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>$null)[0]) } catch { } }
    @{ Cpu = $cpu; Gpu = $gpu }
}

function Format-Temp($v) { if ($null -eq $v) { 'n/a' } else { '{0:N0} C' -f $v } }

# Pure scaling decision. Without a CPU reading the cap drops to 4 (the CPU is unguarded).
function Get-ScaleAction($temp, [bool]$hasCpu, [int]$running, [double]$coolSeconds, [double]$sinceChangeSeconds, [int]$cap) {
    if ($null -eq $temp) { return 'keep' }
    if ($temp -ge 85) { return 'stopall' }
    if ($temp -ge 78) { if ($running -gt 0 -and $sinceChangeSeconds -ge 120) { return 'remove' }; return 'keep' }
    if ($temp -ge 70) { return 'keep' }
    $capEff = if ($hasCpu) { $cap } else { [math]::Min($cap, 4) }
    if ($running -eq 0 -and $coolSeconds -ge 180) { return 'add' }
    if ($coolSeconds -ge 180 -and $sinceChangeSeconds -ge 300 -and $running -lt $capEff) { return 'add' }
    return 'keep'
}

switch ($Mode) {
    'warmup' {
        if ($Passes -lt 1) { throw '-Passes must be at least 1' }
        $state = "$Out\$stateDir"
        $backups = "$Out\$stateDir-backups"
        New-Item -ItemType Directory -Force -Path $backups | Out-Null
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        if (Test-Path $state) {
            Copy-Item $state "$backups\start-$stamp" -Recurse
            "backed up starting state to $backups\start-$stamp"
        } else {
            Write-Warning "no ${state}: pass 1 starts from a fresh world, not from a saved state"
        }
        for ($pass = 1; $pass -le $Passes; $pass++) {
            Remove-Goap 'echo-warmup'
            Start-Goap 'echo-warmup' (Get-GoapEnv 0 'warmup') @()
            $code = docker wait echo-warmup
            $lines = @(docker logs echo-warmup)
            $lines | ForEach-Object { $_ }
            docker rm echo-warmup | Out-Null
            $stats = $lines | Where-Object { $_ -match '^\{.*"rules"' } | Select-Object -Last 1
            if ("$code" -ne '0' -or -not $stats) {
                throw "warmup pass $pass failed (exit $code). Stopped; later passes did not run. Last saved state: $backups (start-$stamp, or after-pass<N>)."
            }
            $s = $stats | ConvertFrom-Json
            "pass $pass of ${Passes}: rules $($s.rules), steps $($s.steps), trials $($s.trials)"
            Copy-Item $state "$backups\after-pass$pass-$stamp" -Recurse
        }
    }
    'compare' {
        if ($ModelWeight -eq 0) { throw 'compare needs -ModelWeight other than 0: the on arm is the model' }
        if (-not (Test-Path "$Out\echo-hunt-model.json")) { throw "compare needs $Out\echo-hunt-model.json (train_hunt_catboost.py output)" }
        Remove-Goap 'echo-compare'
        Start-Goap 'echo-compare' (Get-GoapEnv 0 'compare') @()
        $code = docker wait echo-compare
        $lines = @(docker logs echo-compare)
        $lines | ForEach-Object { $_ }
        docker rm echo-compare | Out-Null
        if ("$code" -ne '0') { throw "compare exited with code $code; see the log above" }
    }
    'train' {
        # -TunePrey workers get their own names, so starting them never removes a running hunter train
        $prefix = if ($TunePrey) { 'echo-tp' } else { 'echo-w' }
        $pattern = if ($TunePrey) { 'prey-results-*.jsonl' } else { 'results-*.jsonl' }
        function Read-Rows { foreach ($f in Get-ChildItem "$Out\$pattern" -ErrorAction SilentlyContinue) { Get-Content $f.FullName } }
        $before = @(Read-Rows).Count
        $started = Get-Date
        for ($i = 0; $i -lt $Workers; $i++) {
            Remove-Goap "$prefix$i"
            Start-Goap "$prefix$i" (Get-GoapEnv $i 'train') @('--restart', 'on-failure:3')
        }
        docker ps --filter "name=^$prefix" --format '{{.Names}} {{.Status}}'
        if ($NoWait) { return }
        if ($AutoScale) {
            $deadline = $started.AddHours($Hours)
            "autoscale: start $Workers, cap $MaxWorkers, until $($deadline.ToString('HH:mm')); Ctrl+C stops the scaling and this report only, training containers keep running without temperature protection"
            $state = @{}; $final = @{}; for ($i = 0; $i -lt $Workers; $i++) { $state[$i] = 'running' }
            $coolSince = $null; $lastChange = $started; $lastStatus = $started.AddMinutes(-10); $heatStops = 0; $warned = $false
            $idRx = '^' + [regex]::Escape($prefix) + '(\d+)$'
            while ($true) {
                $now = Get-Date
                # -Mode stop touches this flag, so a run stopped by hand is never refilled (also while all are stopped for heat)
                if ((Test-Path $stopFlag) -and (Get-Item $stopFlag).LastWriteTime -gt $started) { 'stop was run: scaling ended'; break }
                $runIdx = @(docker ps --filter "name=^$prefix" --format '{{.Names}}' | ForEach-Object { if ($_ -match $idRx) { [int]$matches[1] } })
                $failedNow = 0
                foreach ($i in @($state.Keys | Where-Object { $state[$_] -eq 'running' -and $runIdx -notcontains $_ })) {
                    $c = [int]('0' + (docker inspect --format '{{.State.ExitCode}}' "$prefix$i"))
                    $final[$i] = $c
                    if ($c -eq 0) { $state[$i] = 'done' } else { $state[$i] = 'failed'; $failedNow++; "$(Get-Date -Format 'HH:mm') $prefix$i exited with code $c" }
                }
                foreach ($i in $runIdx) { $state[$i] = 'running' }
                $t = Get-Temps
                $vals = @(@($t.Cpu, $t.Gpu) | Where-Object { $null -ne $_ })
                $temp = $null; if ($vals.Count) { $temp = ($vals | Measure-Object -Maximum).Maximum }
                $hasCpu = $null -ne $t.Cpu
                if (-not $hasCpu -and -not $warned) { Write-Warning 'no CPU temperature from localhost:8085: the CPU is unguarded and workers are capped at 4'; $warned = $true }
                $cool = 0
                if ($null -ne $temp -and $temp -lt 70) { if ($null -eq $coolSince) { $coolSince = $now }; $cool = ($now - $coolSince).TotalSeconds } else { $coolSince = $null }
                $running = @($state.Keys | Where-Object { $state[$_] -eq 'running' }).Count
                $since = ($now - $lastChange).TotalSeconds
                $act = Get-ScaleAction $temp $hasCpu $running $cool $since $MaxWorkers
                $remain = ($deadline - $now).TotalHours
                $slot = $null
                if ($act -eq 'add') { if ($remain -lt 0.05) { $act = 'keep' } else { $slot = @(0..($MaxWorkers - 1) | Where-Object { $runIdx -notcontains $_ -and $state[$_] -ne 'done' })[0]; if ($null -eq $slot) { $act = 'keep' } } }
                $stopIdx = @()
                if ($act -eq 'stopall') { $stopIdx = @($runIdx | Sort-Object -Descending) }
                if ($act -eq 'remove' -and $runIdx.Count) { $stopIdx = @(($runIdx | Measure-Object -Maximum).Maximum) }
                if ($stopIdx.Count) {
                    foreach ($i in $stopIdx) { docker stop -t 30 "$prefix$i" | Out-Null; $state[$i] = 'stopped'; $final[$i] = 'stopped' }
                    $heatStops += $stopIdx.Count; $lastChange = Get-Date
                    "$(Get-Date -Format 'HH:mm') $act at $(Format-Temp $temp): stopped $(($stopIdx | ForEach-Object { "$prefix$_" }) -join ' ')"
                }
                if ($act -eq 'add') {
                    $name = "$prefix$slot"; $hoursText = [math]::Round($remain, 3).ToString([Globalization.CultureInfo]::InvariantCulture)
                    Save-Log $name; Remove-Goap $name
                    Start-Goap $name (Get-GoapEnv $slot 'train' $hoursText) @('--restart', 'on-failure:3')
                    $state[$slot] = 'running'; $lastChange = Get-Date
                    "$(Get-Date -Format 'HH:mm') add $name at $(Format-Temp $temp): $hoursText h left"
                }
                $running = @($state.Keys | Where-Object { $state[$_] -eq 'running' }).Count
                if (($now - $lastStatus).TotalMinutes -ge 10) { $lastStatus = $now; "$(Get-Date -Format 'HH:mm') status: CPU $(Format-Temp $t.Cpu), GPU $(Format-Temp $t.Gpu), running $running, $([math]::Round([math]::Max(0.0, $remain), 2)) h left" }
                if ($failedNow -gt 0 -and $running -eq 0 -and $heatStops -eq 0) { 'workers failed with nothing running and nothing stopped for heat: not restarting'; break }
                $freeAny = @(0..($MaxWorkers - 1) | Where-Object { $state[$_] -ne 'done' -and $state[$_] -ne 'running' }).Count -gt 0
                if ($running -eq 0 -and ((Get-Date) -ge $deadline -or -not $freeAny)) { break }
                Start-Sleep -Seconds 30
            }
            $names = @($final.Keys | Sort-Object | ForEach-Object { "$prefix$_" })
            $codes = @($final.Keys | Sort-Object | ForEach-Object { $final[$_] })
        } else {
            "waiting for $Workers worker(s); Ctrl+C stops only this report, the training keeps running"
            $names = @(0..($Workers - 1) | ForEach-Object { "$prefix$_" })
            $codes = @(docker wait @names)
        }
        $rows = @(Read-Rows)
        $new = $rows.Count - $before
        ''
        "=== training finished after $([math]::Round(((Get-Date) - $started).TotalMinutes, 1)) minutes ==="
        for ($i = 0; $i -lt $names.Count; $i++) {
            if ("$($codes[$i])" -notin @('0', 'stopped')) { "$($names[$i]) FAILED (exit $($codes[$i])): docker logs $($names[$i])" }
        }
        if (-not @($codes | Where-Object { "$_" -notin @('0', 'stopped') }).Count) { 'all workers finished without errors' }
        "new tests: $new (total $($rows.Count))"
        $parsed = @($rows | ForEach-Object { try { $_ | ConvertFrom-Json } catch { } })
        if ($parsed.Count) {
            $m = $parsed | Measure-Object score -Average -Maximum
            "score over all tests in this folder: mean $([math]::Round($m.Average, 3)), best $([math]::Round($m.Maximum, 3))"
        }
        $ErrorActionPreference = 'Continue'
        foreach ($n in $names) { docker logs --tail 30 $n 2>$null | Select-String -Pattern '"out": "([^"]+)"|^promote:' | ForEach-Object { if ($_.Matches[0].Groups[1].Success) { "predictor saved: $($_.Matches[0].Groups[1].Value)" } else { $_.Line } } }
        foreach ($m in @("$Out\memory\echo-memory.json", "$Out\prey-memory.json")) { if (Test-Path $m) { "memory saved: $m" } }
        [console]::Beep(880, 400)
    }
    'stop' {
        Set-Content $stopFlag (Get-Date -Format o)
        $ids = @(docker ps -aq --filter 'name=^echo-')
        if ($ids.Count) { docker stop -t 30 @ids | Out-Null; docker rm @ids | Out-Null }
        "stopped $($ids.Count) containers"
    }
    'report' {
        $rows = @()
        foreach ($file in Get-ChildItem "$Out\results-*.jsonl") {
            foreach ($line in Get-Content $file.FullName) { try { $rows += $line | ConvertFrom-Json } catch { } }
        }
        "evaluations: $($rows.Count)"
        $defaults = @($rows | Where-Object { $_.default -eq $true })
        if ($defaults.Count) {
            "default-knob score: mean $([math]::Round(($defaults | Measure-Object score -Average).Average, 4)) over $($defaults.Count) runs"
        } else { 'default-knob score: none yet' }
        $rows | Sort-Object score -Descending | Select-Object -First 5 | ForEach-Object {
            $per = ($_.scores.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' '
            $knobText = ($_.params.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' '
            "score $($_.score) [$per]"
            "  $knobText"
        }
    }
}
