# Behaviour-cloning data: the CURRENT hunter (CatBoost model + its journals) plays the frozen-player Arena as ever while MAPPO shadow mode logs the exact actor inputs,
# the offered candidates and the one the planner's own first step matched, plus critic state and rewards (same experience files as training).
#   .\tools\mappo\collect-shadow.ps1 -Brain build\brain-train\lcp20v6 -Seeds 16 -Rounds 12 -Run shadow1
#   then:  python tools\mappo\bc.py --gen build\mappo\shadow1\exp --out build\mappo\bc-weights.json
# -Brain: folder with echo-hunt-catboost.json (final model) and gen-NN world folders; -Journals: the folder whose world sub-folders hold echo-moa-* / echo-hunt-corr / echo-bayes-* (default: last gen-NN of -Brain).
# Waits for build\HEAVY_RUN.lock / campaign java, then holds the lock (as run-mappo.ps1 does).
param(
    [Parameter(Mandatory)][string]$Brain,
    [string]$Journals,
    [string]$Run = 'shadow',
    [int]$Seeds = 16, [int]$Rounds = 12, [int]$Threads = 14, [string]$Heap = '3g', [int]$K = 0,
    [string]$Config = 'configs/arena/brain_train_mixed.json', [string]$Variant = 'geared',
    [switch]$NoLock
)
$ErrorActionPreference = 'Stop'
$env:JAVA_HOME = 'C:/Program Files/Eclipse Adoptium/jdk-21.0.11.10-hotspot'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path; Set-Location $root
$Brain = (Resolve-Path $Brain).Path
$model = Join-Path $Brain 'echo-hunt-catboost.json'
if (-not (Test-Path $model)) { throw "no $model (the lcp20v6 run has not finished?)" }
if (-not $Journals) { $Journals = (Get-ChildItem $Brain -Directory -Filter 'gen-*' | Sort-Object Name | Select-Object -Last 1).FullName }
$cfgM = Get-Content (Join-Path $PSScriptRoot 'mappo.json') -Raw | ConvertFrom-Json
if ($K -le 0) { $K = $cfgM.k }
$dir = Join-Path $root "build\mappo\$Run"; New-Item -ItemType Directory -Force $dir | Out-Null
$lock = Join-Path $root 'build\HEAVY_RUN.lock'
if (-not $NoLock) {
    while ((Test-Path $lock) -or @(Get-CimInstance Win32_Process -Filter "Name='java.exe'" | Where-Object { $_.CommandLine -match 'ArenaMain|CampaignMain|arena\.Campaign|:arena:campaign' }).Count -gt 0) { 'machine busy, waiting 10 min'; Start-Sleep 600 }
    "mappo $Run $PID $(Get-Date -Format s)" | Set-Content $lock
}
try {
    $spec = Get-Content $Config -Raw | ConvertFrom-Json
    $spec.variants = [pscustomobject]@{ $Variant = $spec.variants.$Variant }
    $spec.seeds = $Seeds; $spec.seed0 = 700000; $spec.threads = $Threads; $spec.base.rounds = $Rounds
    $spec.base.pLearn = $false; $spec.base | Add-Member -NotePropertyName frozen -NotePropertyValue $true -Force
    $spec.base.retrainEvery = 100000; $spec.base | Add-Member -NotePropertyName learning -NotePropertyValue 'freeze' -Force
    $cf = Join-Path $dir 'shadow.json'; $spec | ConvertTo-Json -Depth 20 | Set-Content -Encoding ascii $cf
    $jvm = "-Xmx$Heap -Decho.advisor=catboost -Decho.model=$model -Darena.moaDir=$dir\journals -Darena.moaPreload=$Journals -Darena.mappo=random -Darena.mappo.mode=shadow -Darena.mappo.out=$dir\exp -Darena.mappo.k=$K"
    $ErrorActionPreference = 'Continue'
    & .\gradlew.bat -q -I (Join-Path $root 'build-mappo\init.gradle') ':arena:campaign' "-Parena.jvm=$jvm" --args="$cf $dir\arena" 2>$null | Where-Object { $_ -notmatch '^progress' }
    if ($LASTEXITCODE) { throw 'shadow collection failed' }
    "shadow data in $dir\exp (current hunter: model + journals from $Journals)"
} finally { if (-not $NoLock -and (Test-Path $lock) -and ((Get-Content $lock -Raw) -match "mappo $Run ")) { Remove-Item $lock -Force } }
