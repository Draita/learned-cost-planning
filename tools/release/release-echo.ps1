# Build the Echo mod jar with a trained brain bundled and install it in the CurseForge test instance.
#   .\tools\release\release-echo.ps1 -Train                 # train a fresh brain (20-round Arena, configs/arena/brain_train.json), then bundle + build + install
#   .\tools\release\release-echo.ps1 -BrainDir <folder>     # bundle an existing brain folder (holds echo-moa-*.csv, or one subfolder that does)
#   .\tools\release\release-echo.ps1                        # rebuild + install with the brain already in mod/src/main/resources/echo_brain
param([switch]$Train, [string]$BrainDir, [string]$Config = 'configs/arena/brain_train.json', [switch]$NoInstall,
      [string]$Mods = "$env:USERPROFILE\curseforge\minecraft\Instances\dreambiome-lastnative\mods")
$ErrorActionPreference = 'Stop'
$jdk21 = 'C:/Program Files/Eclipse Adoptium/jdk-21.0.11.10-hotspot'   # the mod needs JDK 21; set JAVA_HOME to one if this path differs
if (Test-Path $jdk21) { $env:JAVA_HOME = $jdk21 }
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$mods = $Mods
$res = Join-Path $root 'mod\src\main\resources\echo_brain'
$brain = 'echo-moa-hunter.csv', 'echo-moa-talk.csv', 'echo-moa-territory.csv', 'echo-moa-breakoff.csv', 'echo-bayes-territory.csv'   # = Session.BRAIN
Set-Location $root

if ($Train) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmm'
    $BrainDir = Join-Path $root "build\brain-train\$stamp"
    $init = Join-Path $root 'build\bd-train.gradle'
    New-Item -ItemType Directory -Force (Split-Path $init) | Out-Null
    'allprojects { layout.buildDirectory = file("${rootDir}/build-train/${project.name}") }' | Set-Content -Encoding ascii $init
    & .\gradlew.bat -q -I $init :arena:campaign "-Parena.jvm=-Xmx3g -Darena.moaDir=$BrainDir" --args="$Config $BrainDir\arena"
    if ($LASTEXITCODE) { throw 'Arena training failed' }
}

if ($BrainDir) {
    $src = Get-ChildItem $BrainDir -Recurse -Filter 'echo-moa-hunter.csv' | Where-Object { $_.FullName -notmatch '\\(arena|showcase[^\\]*)\\' } | Sort-Object LastWriteTime -Descending | Select-Object -First 1   # a world journal of the latest generation, not the 3-round showcase brain
    if (-not $src) { throw "No echo-moa-hunter.csv under $BrainDir" }
    New-Item -ItemType Directory -Force $res | Out-Null
    Get-ChildItem $res -Filter 'echo-*' | Where-Object Name -ne 'echo-hunt-catboost.json' | Remove-Item   # no stale journal (.1) from an older brain
    foreach ($f in $brain | ForEach-Object { $_; "$_.1" }) {   # .1 = rotated journal, Session seeds both
        $p = Join-Path $src.DirectoryName $f
        if (Test-Path $p) { Copy-Item $p (Join-Path $res $f) -Force; "bundled $f ($((Get-Item $p).Length) B) from $($src.DirectoryName)" }
    }
}

# CatBoost hunter model (tools/train/train-loop.ps1 writes echo-hunt-catboost.json in its run folder): ships in the jar next to the brain CSVs.
# The mod advises with it by default (-Decho.advisor=moa turns it off); a missing or mismatched file falls back to MoaCost.
if ($BrainDir) {
    $m = Get-ChildItem $BrainDir -Recurse -Filter 'echo-hunt-catboost.json' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    New-Item -ItemType Directory -Force $res | Out-Null
    if ($m) { Copy-Item $m.FullName (Join-Path $res 'echo-hunt-catboost.json') -Force; "bundled echo-hunt-catboost.json ($($m.Length) B) from $($m.DirectoryName)" }
}

Push-Location (Join-Path $root 'mod')
& .\gradlew.bat build -x test -q
$code = $LASTEXITCODE; Pop-Location
if ($code) { throw 'Mod build failed' }
$jar = Join-Path $root 'mod\build\libs\echo_entity-1.0.0.jar'
"built $jar"
if ($NoInstall) { return }

# The running game locks the jars: refuse instead of half-copying.
$dest = Join-Path $mods 'echo_entity-1.0.0.jar'
if (Test-Path $dest) {
    try { [IO.File]::Open($dest, 'Open', 'ReadWrite', 'None').Close() } catch { throw 'Installed jar is locked: close Minecraft first' }
}
Copy-Item $jar $dest -Force
$a = (Get-FileHash $jar).Hash; $b = (Get-FileHash $dest).Hash
if ($a -ne $b) { throw "Hash mismatch after copy" }
"installed $dest  sha256 $a"
# config/echo_entity/brain wins over the jar's brain: move an old one aside so new worlds seed from the jar.
$cfg = Join-Path (Split-Path $mods) 'config\echo_entity\brain'
if ($BrainDir -and (Get-ChildItem $cfg -Filter 'echo-moa-*' -ErrorAction SilentlyContinue)) {
    $bak = "$cfg.bak-$(Get-Date -Format 'yyyyMMdd-HHmm')"
    Move-Item $cfg $bak; "moved old config brain to $bak (new worlds now seed from the jar)"
}
"existing worlds keep their own journals (echo-moa-*.csv in the world folder); make a new world to test the new brain"
