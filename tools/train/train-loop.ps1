# Echo hunter training loop: play a generation in the Arena with the current CatBoost model (+ live correction), then retrain CatBoost on ALL generations so far
# (recency weighted), gate it (held-out worlds: must beat the constant baseline and the previous model) and use the winner for the next generation.
#   .\tools\train\train-loop.ps1 -Generations 6                       # 6 generations of configs/arena/brain_train_mixed.json's variants
#   .\tools\train\train-loop.ps1 -Minutes 180 -Seeds 8 -Rounds 12     # as many generations as fit in 3 hours
#   .\tools\train\train-loop.ps1 -Generations 2 -Seeds 4 -Rounds 3 -Threads 8 -Run smoke    # pipeline smoke test
# Out: build\brain-train\<Run>\gen-NN\<variant>-<seed>\echo-moa-hunter.csv (journals), gen-NN\arena\*.rounds.csv, model-NN.json (+ .metrics.json), echo-hunt-catboost.json (final winner),
#      summary.csv (one row per generation). Hand the folder to: .\tools\release\release-echo.ps1 -BrainDir build\brain-train\<Run>   (bundles the model json too)
# -Player: the simulated Arena player (PlayerGoap v2, Arena-only, never shipped) gets the same treatment: it journals its macro outcomes (gen-NN/<variant>-<seed>/echo-player.csv, append-only),
#   a player CatBoost model is retrained on all player journals each generation (configs/schema/player_schema.json, same recency / held-out / gate rules, --prev = the current player model),
#   and the winner plays the next generation as base + live per-world residual correction (-Darena.playerModel). Out: player-model-NN.json (+ .metrics.json), echo-player-catboost.json (final).
#   -League N: N percent of the worlds of a generation play a random OLDER player model instead of the current one (-Darena.playerModels / -Darena.playerLeague), default 0 = off.
# Generation 0 has no model unless -InitModel is given: MoaCost advises (the model file does not exist yet, so -Decho.advisor=catboost falls back).
param(
    [string]$Run = (Get-Date -Format 'loop-yyyyMMdd-HHmm'),
    [int]$Generations = 0,            # 0 with -Minutes = until the time is up
    [double]$Minutes = 0,
    [string]$Config = 'configs/arena/brain_train_mixed.json',
    [int]$Seeds = 8,                  # seeds per variant per generation (each variant of the config runs this many worlds)
    [int]$Rounds = 12,                # player lives per world per generation
    [switch]$NoShowcase,              # showcase is ON by default: one fixed world (seed 4242, 1 round, same settings) per generation with that generation's model: gen-NN/showcase/replay (+ final/). Never feeds training or the gate
    [switch]$Showcase,                # kept for old command lines (now the default)
    [string]$ShowcaseSeeds = '4242',  # fixed showcase worlds, e.g. '4242,4243,4244': the first goes to showcase/, the others to showcase-<seed>/
    [int]$Plateau = 0,                # stop once neither gate (hunter, and player with -Player) adopted a new model for this many generations in a row; -Generations then acts as a max (0 = no max); 0 = off
    [string]$RoundsSchedule = '',     # per-generation rounds, e.g. '6,12,18' (the last value repeats); overrides -Rounds
    [int]$Threads = 16,
    [long]$PlanNanos = 0,             # -Darena.planNanos (0 = Arena default, the mod's 8 ms); pin both for hosts that differ
    [long]$PlanBudget = -1,           # -Darena.planBudget (-1 = default 10 ms per tick, 0 = no shared budget)
    [double]$HalfLife = 1.5,          # generations until a row weighs half (older generations played against opponents that no longer exist)
    [switch]$BalanceWorlds,
    [switch]$NoAdvantage,             # hunter labels are scored against the situation's baseline (trainer --advantage) unless this is set
    [double]$KillWeight = 3.0,        # extra sample weight for hunter rows in the window before a kill (trainer --kill-weight)
    [string]$InitModel,
    [ValidateSet("CPU","GPU")][string]$TaskType = "CPU",   # CatBoost device for every fit (GPU ~6x faster, numerically different)
    [switch]$Player,                  # also train the Arena player's macro model (turns playerV2 on for the generation's worlds)
    [int]$League = 0,                 # with -Player: percent of worlds per generation that play a random older player model
    [string]$InitPlayerModel,
    [int]$PlayerFolds = 5,
    [int]$HunterFolds = 5,            # hunter gate the same way: every world of the latest generation, out of fold (a 1-world holdout made pass/fail noise); 0 = one hashed world split
    [string]$PriorRun,                # continue an earlier run: its gen-NN journals train as older generations (oldest first, recency weighted), pair with -InitModel/-InitPlayerModel
    [switch]$FinalRefit,              # at the end, refit on all rows (gate vs current model and constant only) and use that as the final model if it passes
    [string]$Heap = '3g',
    [int]$Start = 0                   # resume a run at this generation: earlier gen-NN folders stay, the models in use are the last that passed in summary.csv
)
$ErrorActionPreference = 'Stop'
if ($Generations -le 0 -and $Minutes -le 0 -and $Plateau -le 0) { throw 'give -Generations and/or -Minutes' }
$env:JAVA_HOME = 'C:/Program Files/Eclipse Adoptium/jdk-21.0.11.10-hotspot'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $root
$dir = Join-Path $root "build\brain-train\$Run"
$prior = if ($PriorRun) { @(Get-ChildItem (Join-Path $root "build\brain-train\$PriorRun") -Directory -Filter 'gen-*' | Sort-Object Name | ForEach-Object FullName) } else { @() }
New-Item -ItemType Directory -Force $dir | Out-Null
$init = Join-Path $root 'build\bd-loop.gradle'   # own build dir: does not fight another gradle run over build/
'allprojects { layout.buildDirectory = file("${rootDir}/build-loop/${project.name}") }' | Set-Content -Encoding ascii $init
$summary = Join-Path $dir 'summary.csv'
if (-not (Test-Path $summary)) { 'gen,model,play_s,train_s,rounds,kill_pct,echo_deaths_per_round,deaths_per_kill,rows,heldout_logloss,const_logloss,prev_logloss,heldout_auc,gate,exit,p_model,p_rows,p_heldout_logloss,p_const_logloss,p_prev_logloss,p_heldout_auc,p_gate,p_exit,loot_pct,escape_pct,kill_pct_first4,action_auc_gain,p_action_auc_gain' | Set-Content $summary }

$current = $null
if ($InitModel) { $current = Join-Path $dir 'model-init.json'; Copy-Item $InitModel $current -Force }
$pcurrent = $null
$pold = @()                           # earlier player models that passed the gate (the league pool)
if ($InitPlayerModel) { $pcurrent = Join-Path $dir 'player-model-init.json'; Copy-Item $InitPlayerModel $pcurrent -Force }
$t0 = Get-Date
$lastGen = 0.0
# seed0 from a stable hash of the run name: a -PriorRun continuation (or any other run) never replays the maps an earlier run trained/gated on
$seed0 = [int]([BitConverter]::ToUInt32([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($Run)), 0) % 1000000)
"seeds: seed0 $seed0 + 100 * generation (from run name '$Run')"
$stale = 0; $bestKill = -1.0
# the same world every generation (fixed seed, own journals so it never feeds training): the replays show what changed
$scSeeds = @($ShowcaseSeeds -split ',' | ForEach-Object { [long]$_ })
function Record-Showcase([string]$where, [string]$model, [string]$pmodel) { foreach ($sc in $scSeeds) { Record-One $where $model $pmodel $sc } }
function Record-One([string]$where, [string]$model, [string]$pmodel, [long]$scSeed) {
    $sd = Join-Path $where $(if ($scSeed -eq $scSeeds[0]) { 'showcase' } else { "showcase-$scSeed" }); New-Item -ItemType Directory -Force $sd | Out-Null
    $sp = Get-Content $Config -Raw | ConvertFrom-Json
    $first = ($sp.variants.PSObject.Properties | Select-Object -First 1).Name
    $sp.variants = [pscustomobject]@{ showcase = $sp.variants.$first }
    $sp.seeds = 1; $sp.seed0 = $scSeed; $sp.threads = 1; $sp.base.rounds = 1
    $sp.base | Add-Member -NotePropertyName record -NotePropertyValue 1 -Force
    if ($Player) { $sp.base | Add-Member -NotePropertyName playerV2 -NotePropertyValue $true -Force }
    $cf = Join-Path $sd 'showcase.json'; $sp | ConvertTo-Json -Depth 20 | Set-Content -Encoding ascii $cf
    $brainDir = Join-Path $sd 'brain'; $arenaDir = Join-Path $sd 'arena'; $replays = Join-Path 'build' 'arena-replays'
    $j = "-Xmx$Heap -Darena.moaDir=$brainDir -Decho.advisor=catboost"
    if ($model) { $j += " -Decho.model=$model" }
    if ($Player) { $j += " -Darena.playerDir=$brainDir"; if ($pmodel) { $j += " -Darena.playerModel=$pmodel" } }
    if ($PlanNanos -gt 0) { $j += " -Darena.planNanos=$PlanNanos" }
    if ($PlanBudget -ge 0) { $j += " -Darena.planBudget=$PlanBudget" }
    $before = @(Get-ChildItem $replays -Directory -ErrorAction SilentlyContinue | ForEach-Object FullName)
    $ErrorActionPreference = 'Continue'   # javac/planner notes on stderr are not failures (function scope only)
    & .\gradlew.bat -q -I $init ":arena:campaign" "-Parena.jvm=$j" --args="$cf $arenaDir" 2>$null | Where-Object { $_ -notmatch '^progress' }
    $new = Get-ChildItem $replays -Directory -ErrorAction SilentlyContinue | Where-Object { $before -notcontains $_.FullName } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $dest = Join-Path $sd 'replay'
    if ($new) { Copy-Item $new.FullName $dest -Recurse -Force; "  showcase replay -> $dest" } else { '  showcase: no replay written' }
}
if ($Start -gt 0) {
    $done = @(Import-Csv $summary | Where-Object { [int]$_.gen -lt $Start })
    Set-Content $summary ((Get-Content $summary | Select-Object -First 1), ($done | ConvertTo-Csv -NoTypeInformation | Select-Object -Skip 1 | ForEach-Object { $_ -replace '"', '' }))
    foreach ($r in $done) {
        if ($r.exit -eq '0') { $current = Join-Path $dir ('model-{0:D2}.json' -f [int]$r.gen) }
        if ($r.p_exit -eq '0') { if ($pcurrent) { $pold += $pcurrent }; $pcurrent = Join-Path $dir ('player-model-{0:D2}.json' -f [int]$r.gen) }
    }
    "resume at generation ${Start}: hunter $current, player $pcurrent"
}
for ($g = $Start; ($Generations -le 0 -or $g -lt $Generations); $g++) {
    $elapsed = ((Get-Date) - $t0).TotalMinutes
    if ($Minutes -gt 0 -and $g -gt 0 -and $elapsed + $lastGen * 1.1 -gt $Minutes) { "time budget used ($([math]::Round($elapsed,1)) of $Minutes min): stopping before generation $g"; break }
    $tag = '{0:D2}' -f $g
    $gdir = Join-Path $dir "gen-$tag"
    if (Test-Path $gdir) { Remove-Item -Recurse -Force $gdir }
    # per-generation config: the config's variants, our seeds/rounds/threads, fresh worlds (seed0 moves on)
    $spec = Get-Content $Config -Raw | ConvertFrom-Json
    $spec.seeds = $Seeds; $spec.seed0 = $seed0 + 100 * $g; $spec.threads = $Threads; $spec.base.rounds = $(if ($RoundsSchedule) { $rs = @($RoundsSchedule -split ',' | ForEach-Object { [int]$_ }); $rs[[Math]::Min($g, $rs.Count - 1)] } else { $Rounds })
    $cfgFile = Join-Path $dir "gen-$tag.json"
    if ($Player) { $spec.base | Add-Member -NotePropertyName playerV2 -NotePropertyValue $true -Force }
    $spec | ConvertTo-Json -Depth 20 | Set-Content -Encoding ascii $cfgFile
    $jvm = "-Xmx$Heap -Darena.moaDir=$gdir -Decho.advisor=catboost"
    if ($current) { $jvm += " -Decho.model=$current" }
    if ($Player) {
        $jvm += " -Darena.playerDir=$gdir"
        if ($pcurrent) { $jvm += " -Darena.playerModel=$pcurrent" }
        if ($League -gt 0 -and $pold.Count -gt 0) { $jvm += " -Darena.playerModels=$($pold -join ',') -Darena.playerLeague=$([math]::Round($League / 100.0, 3).ToString([cultureinfo]::InvariantCulture))" }
    }
    if ($PlanNanos -gt 0) { $jvm += " -Darena.planNanos=$PlanNanos" }
    if ($PlanBudget -ge 0) { $jvm += " -Darena.planBudget=$PlanBudget" }
    "== generation ${g}: model $(if ($current) { Split-Path $current -Leaf } else { 'none (MoaCost)' }), $Seeds seeds x $($spec.base.rounds) rounds, $Threads threads"
    if (-not $NoShowcase) { Record-Showcase $gdir $current $pcurrent }
    $p0 = Get-Date
    & .\gradlew.bat -q -I $init ":arena:campaign" "-Parena.jvm=$jvm" --args="$cfgFile $gdir\arena"
    if ($LASTEXITCODE) { throw "Arena generation $g failed" }
    $play = ((Get-Date) - $p0).TotalSeconds

    # play metrics over every variant and seed of the generation
    $rows = Get-ChildItem "$gdir\arena" -Filter '*.rounds.csv' | ForEach-Object { Import-Csv $_.FullName }
    $n = $rows.Count
    $kills = ($rows | Measure-Object -Property kill -Sum).Sum
    $deaths = ($rows | Measure-Object -Property deaths -Sum).Sum
    $killPct = if ($n) { 100 * $kills / $n } else { 0 }
    # fair comparison across runs with different round counts: kill % over rounds 0-3 of every world only (a world = one rounds.csv; later rounds meet a pack that learned)
    $early = @($rows | Where-Object { [int]$_.round -lt 4 })
    $killFirst4 = if ($early.Count) { 100 * ($early | Measure-Object -Property kill -Sum).Sum / $early.Count } else { 0 }
    $dpr = if ($n) { $deaths / $n } else { 0 }
    $dpk = if ($kills -gt 0) { $deaths / $kills } else { 0 }
    $lootPct = if ($n) { 100 * ($rows | Measure-Object -Property looted -Sum).Sum / $n } else { 0 }
    $escPct = if ($n -and $rows[0].PSObject.Properties['escaped']) { 100 * ($rows | Measure-Object -Property escaped -Sum).Sum / $n } else { 0 }   # looted = got the loot (escapes included), escaped = got out with it

    # retrain on all generations so far; the winner plays the next one
    $gens = @($prior) + @(0..$g | ForEach-Object { Join-Path $dir ('gen-{0:D2}' -f $_) })
    $out = Join-Path $dir "model-$tag.json"
    $pyArgs = @($gens) + @('--out', $out, '--half-life', $HalfLife, '--threads', $Threads, '--folds', $HunterFolds) + @("--task-type", $TaskType)
    if ($BalanceWorlds) { $pyArgs += '--balance-worlds' }
    if (-not $NoAdvantage) { $pyArgs += '--advantage' }; $pyArgs += @('--kill-weight', $KillWeight)
    if ($current) { $pyArgs += @('--prev', $current) }
    $q0 = Get-Date
    python tools/train/train_echo_catboost.py @pyArgs
    $code = $LASTEXITCODE
    $train = ((Get-Date) - $q0).TotalSeconds
    $m = if (Test-Path "$dir\model-$tag.metrics.json") { Get-Content "$dir\model-$tag.metrics.json" -Raw | ConvertFrom-Json } else { $null }
    $used = if ($current) { Split-Path $current -Leaf } else { 'none' }
    if ($code -eq 0) { $current = $out }   # 2 = constant not beaten, 3 = previous kept, 4 = too little data: keep playing with what we have
    # the player model, same data rules: all player journals so far, gated on held-out worlds vs constant and vs the current player model
    $pm = $null; $pcode = ''; $pused = ''
    if ($Player) {
        $pout = Join-Path $dir "player-model-$tag.json"
        $ppy = @($gens) + @('--out', $pout, '--half-life', $HalfLife, '--threads', $Threads, '--schema', 'configs/schema/player_schema.json', '--journal', 'echo-player.csv', '--folds', $PlayerFolds, '--depth', 3, '--l2', 100, '--iterations', 200, '--learning-rate', .03) + @("--task-type", $TaskType)
        if ($BalanceWorlds) { $ppy += '--balance-worlds' }
        if ($pcurrent) { $ppy += @('--prev', $pcurrent) }
        $q1 = Get-Date
        python tools/train/train_echo_catboost.py @ppy
        $pcode = $LASTEXITCODE
        $train += ((Get-Date) - $q1).TotalSeconds
        $pm = if (Test-Path "$dir\player-model-$tag.metrics.json") { Get-Content "$dir\player-model-$tag.metrics.json" -Raw | ConvertFrom-Json } else { $null }
        $pused = if ($pcurrent) { Split-Path $pcurrent -Leaf } else { 'none' }
        if ($pcode -eq 0) { if ($pcurrent) { $pold += $pcurrent }; $pcurrent = $pout }
    }
    $f = { param($v) if ($null -eq $v) { '' } else { ('{0:F4}' -f [double]$v) } }
    ('{0},{1},{2:F0},{3:F0},{4},{5:F1},{6:F2},{7:F2},{8},{9},{10},{11},{12},{13},{14}' -f $g, $used, $play, $train, $n, $killPct, $dpr, $dpk,
        $(if ($m) { $m.rows } else { '' }), (& $f $m.held_out_logloss), (& $f $m.const_logloss), (& $f $m.prev_logloss), (& $f $m.held_out_auc), $(if ($m) { $m.gate } else { 'no_metrics' }), $code) + (',{0},{1},{2},{3},{4},{5},{6},{7},{8:F1},{9:F1}' -f $pused, $(if ($pm) { $pm.rows } else { '' }), (& $f $pm.held_out_logloss), (& $f $pm.const_logloss), (& $f $pm.prev_logloss), (& $f $pm.held_out_auc), $(if ($Player) { if ($pm) { $pm.gate } else { 'no_metrics' } } else { '' }), $pcode, $lootPct, $escPct) + (',{0:F1}' -f $killFirst4) + (',{0},{1}' -f (& $f $m.action_auc_gain), (& $f $pm.action_auc_gain)) | Add-Content $summary
    $lastGen = ((Get-Date) - $p0).TotalMinutes
    if ($Player) { "  player model: gate $(if ($pm) { $pm.gate } else { '?' }) (exit $pcode), loot $([math]::Round($lootPct,1))%, escape $([math]::Round($escPct,1))%" }
    "generation ${g}: play $([math]::Round($play))s, train $([math]::Round($train))s, kill $([math]::Round($killPct,1))%, gate $(if ($m) { $m.gate } else { '?' }) (exit $code)"
    # plateau: no gate (hunter exit 0; player exit 0 with -Player) adopted a new model
    if ($code -eq 0 -or ($Player -and $pcode -eq 0)) { $stale = 0 } else { $stale++ }
    $bestKill = [math]::Max($bestKill, $killPct)
    if ($Plateau -gt 0 -and $stale -ge $Plateau) { "plateau: no new hunter$(if ($Player) { '/player' }) model for $stale generation(s) (gate exit $code$(if ($Player) { "/$pcode" }); best kill $([math]::Round($bestKill,1))%): stopping"; break }
}

if ($FinalRefit -and $g -gt 0) {
    $all = @($prior) + @(0..($g - 1) | ForEach-Object { Join-Path $dir ('gen-{0:D2}' -f $_) })
    $out = Join-Path $dir 'model-final-refit.json'
    $pyArgs = @($all) + @('--out', $out, '--half-life', $HalfLife, '--threads', $Threads, '--refit') + @("--task-type", $TaskType)
    if ($BalanceWorlds) { $pyArgs += '--balance-worlds' }
    if (-not $NoAdvantage) { $pyArgs += '--advantage' }; $pyArgs += @('--kill-weight', $KillWeight)
    if ($current) { $pyArgs += @('--prev', $current) }   # the refit must also beat the model in use (else a worse refit would ship)
    python tools/train/train_echo_catboost.py @pyArgs
    if ($LASTEXITCODE -eq 0) { $current = $out }
}
if ($pcurrent) { Copy-Item $pcurrent (Join-Path $dir 'echo-player-catboost.json') -Force; "final player model: $pcurrent -> $dir\echo-player-catboost.json" }
if ($current) {
    Copy-Item $current (Join-Path $dir 'echo-hunt-catboost.json') -Force
    if (-not $NoShowcase) { Record-Showcase (Join-Path $dir 'final') $current $pcurrent }
    "final model: $current -> $dir\echo-hunt-catboost.json"
} else { 'no model passed the gate' }
"summary: $summary"
Get-Content $summary
