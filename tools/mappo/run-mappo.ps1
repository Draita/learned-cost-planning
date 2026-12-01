# MAPPO training loop for the Echo hunters (Arena only, never shipped): play a generation with the current actor -> Python PPO update -> next actor.
#   .\tools\mappo\run-mappo.ps1 -Generations 20 -Plateau 6          # resumable: re-run with the same -Run (and -Start) to continue
#   .\tools\mappo\run-mappo.ps1 -Run smoke -Generations 1 -Seeds 2 -Rounds 10 -Threads 2
# Out: build\mappo\<Run>\gen-NN\{exp\exp-*.bin, arena\*.rounds.csv}, weights-NN.json (actor that played gen NN; weights-(NN+1) is the update), ckpt.pt (critic + optimisers), stats.csv (trainer), summary.csv (play metrics).
# The player is the frozen rule/goap player (pLearn false, frozen true); the hunters' own learners are frozen and the learned estimates are off (moaWeight 0), so the actor is the only learner.
# Holds build\HEAVY_RUN.lock while it runs (and waits first while another heavy run holds it or a campaign java process exists).
param(
    [string]$Run = (Get-Date -Format 'mappo-yyyyMMdd-HHmm'),
    [int]$Generations = 20,
    [int]$Plateau = 0,              # stop when the generation kill % has not beaten its best for this many generations (0 = off)
    [double]$Minutes = 0,
    [int]$Seeds = 12,               # worlds per generation
    [int]$Rounds = 12,              # player lives per world
    [int]$Threads = 14,
    [int]$K = 0,                    # planner-ranked spots on offer (0 = mappo.json "k")
    [string]$Heap = '3g',
    [int]$Start = 0,
    [string]$Config = 'configs/arena/brain_train_mixed.json',
    [string]$Variant = 'geared',
    [string]$InitWeights,           # warm start (bc.py output): becomes weights-00 and the KL-to-BC reference of the PPO updates
    [switch]$NoLock
)
$ErrorActionPreference = 'Stop'
$env:JAVA_HOME = 'C:/Program Files/Eclipse Adoptium/jdk-21.0.11.10-hotspot'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $root
$dir = Join-Path $root "build\mappo\$Run"; New-Item -ItemType Directory -Force $dir | Out-Null
$cfg = Get-Content (Join-Path $PSScriptRoot 'mappo.json') -Raw | ConvertFrom-Json
if ($K -le 0) { $K = $cfg.k }
$init = Join-Path $root 'build-mappo\init.gradle'
$py = 'python'
$lock = Join-Path $root 'build\HEAVY_RUN.lock'
function Wait-Machine {
    while ($true) {
        $busy = (Test-Path $lock) -or @(Get-CimInstance Win32_Process -Filter "Name='java.exe'" | Where-Object { $_.CommandLine -match 'ArenaMain|CampaignMain|arena\.Campaign|:arena:campaign' }).Count -gt 0
        if (-not $busy) { return }
        "machine busy (lock or campaign java), waiting 10 min"; Start-Sleep 600
    }
}
if (-not $NoLock) { Wait-Machine; "mappo $Run $PID $(Get-Date -Format s)" | Set-Content $lock }
try {
    $seed0 = [int]([BitConverter]::ToUInt32([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($Run)), 0) % 1000000)
    $w0 = Join-Path $dir 'weights-00.json'
    if ($InitWeights -and -not (Test-Path $w0)) { Copy-Item $InitWeights $w0 }
    $bcArgs = if ($InitWeights) { @('--bc', $InitWeights) } else { @() }
    if (-not (Test-Path $w0)) { & $py (Join-Path $PSScriptRoot 'train.py') --init $w0 --cfg (Join-Path $PSScriptRoot 'mappo.json'); if ($LASTEXITCODE) { throw 'init failed' } }
    $summary = Join-Path $dir 'summary.csv'
    if (-not (Test-Path $summary)) { 'gen,rounds,kill_pct,echo_deaths_per_round,deaths_per_kill,exp_bytes,play_s,train_s,opp_side,back_mate_view,strike_spread_s' | Set-Content $summary }
    $best = -1.0; $stale = 0
    foreach ($r in (Import-Csv $summary)) { if ([double]$r.kill_pct -gt $best) { $best = [double]$r.kill_pct; $stale = 0 } else { $stale++ } }
    $t0 = Get-Date; $lastGen = 0.0
    for ($g = $Start; $g -lt $Generations; $g++) {
        $el = ((Get-Date) - $t0).TotalMinutes
        if ($Minutes -gt 0 -and $g -gt $Start -and $el + $lastGen * 1.1 -gt $Minutes) { 'time budget used, stopping'; break }
        $tag = '{0:D2}' -f $g; $gdir = Join-Path $dir "gen-$tag"
        if (Test-Path $gdir) { Remove-Item -Recurse -Force $gdir }
        New-Item -ItemType Directory -Force $gdir | Out-Null
        $spec = Get-Content $Config -Raw | ConvertFrom-Json
        $v = $spec.variants.$Variant
        $spec.variants = [pscustomobject]@{ $Variant = $v }
        $spec.seeds = $Seeds; $spec.seed0 = $seed0 + 100 * $g; $spec.threads = $Threads; $spec.base.rounds = $Rounds
        $spec.base.pLearn = $false; $spec.base | Add-Member -NotePropertyName frozen -NotePropertyValue $true -Force
        $spec.base.retrainEvery = 100000; $spec.base | Add-Member -NotePropertyName learning -NotePropertyValue 'freeze' -Force
        $spec.base | Add-Member -NotePropertyName tune -NotePropertyValue ([pscustomobject]@{ moaWeight = 0; modelWeight = 0; explore = 0 }) -Force
        $cf = Join-Path $dir "gen-$tag.json"; $spec | ConvertTo-Json -Depth 20 | Set-Content -Encoding ascii $cf
        $w = Join-Path $dir "weights-$tag.json"
        $jvm = "-Xmx$Heap -Darena.mappo=$w -Darena.mappo.out=$gdir\exp -Darena.mappo.k=$K"
        "== generation ${g}: $Seeds worlds x $Rounds rounds, $Threads threads, K=$K"
        $p0 = Get-Date
        $ErrorActionPreference = 'Continue'
        & .\gradlew.bat -q -I $init ':arena:campaign' "-Parena.jvm=$jvm" --args="$cf $gdir\arena" 2>$null | Where-Object { $_ -notmatch '^progress' }
        $ec = $LASTEXITCODE; $ErrorActionPreference = 'Stop'
        if ($ec) { throw "Arena generation $g failed" }
        $play = ((Get-Date) - $p0).TotalSeconds
        $rows = Get-ChildItem "$gdir\arena" -Filter '*.rounds.csv' | ForEach-Object { Import-Csv $_.FullName }
        $n = $rows.Count
        $kills = ($rows | Measure-Object -Property kill -Sum).Sum; $deaths = ($rows | Measure-Object -Property deaths -Sum).Sum
        $m = { param($c) if ($n -and $rows[0].PSObject.Properties[$c]) { ($rows | Measure-Object -Property $c -Average).Average } else { 0 } }
        $killPct = if ($n) { 100 * $kills / $n } else { 0 }
        $t1 = Get-Date
        & $py (Join-Path $PSScriptRoot 'train.py') --cfg (Join-Path $PSScriptRoot 'mappo.json') --gen "$gdir\exp" --weights $w --out (Join-Path $dir ('weights-{0:D2}.json' -f ($g + 1))) --ckpt (Join-Path $dir 'ckpt.pt') --stats (Join-Path $dir 'stats.csv') @bcArgs --genindex $g
        if ($LASTEXITCODE) { throw "trainer failed on generation $g (exit $LASTEXITCODE)" }
        $train = ((Get-Date) - $t1).TotalSeconds
        $dec = (Get-ChildItem "$gdir\exp" -Filter 'exp-*.bin' | Measure-Object -Property Length -Sum).Sum
        $dpr = if ($n) { $deaths / $n } else { 0 }; $dpk = if ($kills -gt 0) { $deaths / $kills } else { 0 }
        ('{0},{1},{2:F1},{3:F3},{4:F2},{5},{6:F0},{7:F0},{8:F2},{9:F2},{10:F2}' -f $g, $n, $killPct, $dpr, $dpk, $dec, $play, $train, (& $m 'opp_side'), (& $m 'back_mate_view'), (& $m 'strike_spread_s')) | Add-Content $summary
        $lastGen = ((Get-Date) - $p0).TotalMinutes
        "gen $g done: kill $([math]::Round($killPct,1)) %, deaths/round $([math]::Round($dpr,2)), play $([math]::Round($play)) s, train $([math]::Round($train)) s"
        if ($killPct -gt $best) { $best = $killPct; $stale = 0 } else { $stale++ }
        if ($Plateau -gt 0 -and $stale -ge $Plateau) { "plateau: no new best kill % in $Plateau generations"; break }
    }
} finally { if (-not $NoLock -and (Test-Path $lock) -and ((Get-Content $lock -Raw) -match "mappo $Run ")) { Remove-Item $lock -Force } }
