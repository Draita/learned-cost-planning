# Comparisons: Echo plan depth (cost vs MoA ranking) and player v1 vs v2. Pinned mod budgets (8 ms plan, 10 ms/tick).
param([string]$Out = 'build\eval\cmp')
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $env:JAVA_HOME) { $env:JAVA_HOME = 'C:\Program Files\Eclipse Adoptium\jdk-21.0.11.10-hotspot' }
$pin = '-Darena.planNanos=8000000 -Darena.planBudget=10000000'
$runs = [ordered]@{
  'depth-off'      = @('tools\arena\cmp_echo_depth.json', '')
  'depth2-moa'     = @('tools\arena\cmp_echo_depth.json', '-Dgoap.deepen=true -Dgoap.maxMoves=2')
  'depth3-moa'     = @('tools\arena\cmp_echo_depth.json', '-Dgoap.deepen=true -Dgoap.maxMoves=3')
  'depth4-moa'     = @('tools\arena\cmp_echo_depth.json', '-Dgoap.deepen=true -Dgoap.maxMoves=4')
  'depth4-cost'    = @('tools\arena\cmp_echo_depth.json', '-Dgoap.deepen=true -Dgoap.maxMoves=4 -Dgoap.moaRank=false')
  'player'         = @('tools\arena\cmp_player.json', '')
}
Push-Location $root
try {
  foreach ($k in $runs.Keys) {
    $cfg, $extra = $runs[$k]
    $t = Get-Date; Write-Host "== $k start $t"
    & .\gradlew.bat -q :arena:campaign "-Parena.jvm=$pin $extra" "--args=$cfg $Out\$k" *> "$Out-$k.log"
    Write-Host "== $k done exit=$LASTEXITCODE in $([int]((Get-Date)-$t).TotalMinutes) min"
  }
} finally { Pop-Location }
