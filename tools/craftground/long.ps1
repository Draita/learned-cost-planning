# One long, scored bot run with the monster. Learning (both predictors and the monster's memory) carries over in -Out.
#   powershell -ExecutionPolicy Bypass -File tools\craftground\long.ps1 -Goal wood [-Site forest] [-Minutes 10]
#   -Goal wood|wander|goto|mixed   -Predictor 1 (default, original) | 2 (Predictor 2 ranks the places)
#   -Move path|table|catboost      -NoMoa (MOA learns, changes nothing)      -NoMonster     ranking: python bot.py rank (printed after each run)
# What was learned before this run is copied to <Out>\backups\<time> first.
param(
    [ValidateSet('wood', 'wander', 'goto', 'mixed')][string]$Goal = 'mixed',
    [string]$Site = 'plains',
    [ValidateSet('train', 'heldout')][string]$Split = 'train',
    [double]$Minutes = 10,
    [ValidateSet(1, 2)][int]$Predictor = 1,
    [ValidateSet('path', 'table', 'catboost')][string]$Move = 'path',
    [switch]$NoMonster,
    [switch]$NoMoa,
    [int]$Seed = 0,
    [string]$Out
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $Out) { $Out = "$root\build\craftground\long" }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path

$keep = @('predictor-state', 'memory', 'predictor2.jsonl', 'moa') | Where-Object { Test-Path "$Out\$_" }
if ($keep) {
    $backup = "$Out\backups\$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    New-Item -ItemType Directory -Force $backup | Out-Null
    foreach ($item in $keep) { if ($item -ne 'memory') { Copy-Item "$Out\$item" $backup -Recurse } else { Copy-Item "$Out\memory\*.json" $backup } }
}

$image = if ($Move -eq 'path') { 'last-native-craftground' } else { 'lastnive-goap-craftground' }
$bot = "python -u /echo/bot.py run --goal $Goal --site $Site --split $Split --move $Move --seed $Seed --limit $([int]($Minutes * 60))"
if ($NoMonster) { $bot += ' --no-monster' }
if ($NoMoa) { $bot += ' --no-moa' }
$timeout = [int](900 + $Minutes * 90)
$name = "echo-long-$(Get-Date -Format 'HHmmss')-$PID"
$docker = @('run', '--rm', '--name', $name, '--init', '-e', 'ALSOFT_DRIVERS=null', '-e', 'MODE=smoke', '-e', 'PREY=1',
    '-e', "ECHO_PREDICTOR=$Predictor", '-e', 'ECHO_PREDICTOR2_LOG=/out/predictor2.jsonl', '-e', 'ECHO_MOA_DIR=/out/moa',
    '-v', "$root\build\craftground\mods:/input:ro", '-v', "$root\tools\craftground:/echo:ro",
    '-v', "$root\tools\sim2real:/sim2real:ro", '-v', "${Out}:/out")
if (Test-Path "$Out\predictor-state\dimensions") { $docker += @('-v', "$Out\predictor-state:/state:ro") }
$docker += @('--entrypoint', 'sh', $image, '-c', "timeout $timeout sh /echo/entrypoint.sh xvfb-run -a $bot")
$log = "$Out\$name.log"
$ErrorActionPreference = 'Continue'  # 5.1: stderr from docker would otherwise end the script
& docker @docker 2>&1 | ForEach-Object { "$_" } | Set-Content -Encoding utf8 $log
$code = $LASTEXITCODE
$result = Select-String -Path $log -Pattern '^BOT_RESULT ' | Select-Object -Last 1
if (-not $result) { Get-Content $log -Tail 30; throw "run failed (exit $code); full log: $log" }
$result.Line
$env:BOT_OUT = $Out
python "$PSScriptRoot\bot.py" rank
