# Installs the standalone GOAP mod and the PlayerPredictor build it needs; moves the original LastNative jar aside. -Remove restores.
param([switch]$Remove, [string]$Mods = "$env:USERPROFILE\curseforge\minecraft\Instances\dreambiome-lastnative\mods")
$ErrorActionPreference = 'Stop'
$goap = Join-Path $Mods 'echo_entity-1.0.0.jar'
$predictor = Join-Path $Mods 'player-predictor-1.0.0.jar'
$backup = "$predictor.before-goap"
$old = Join-Path $Mods 'last-native-1.0.0.jar'
$oldBackup = "$old.before-goap"
$newGoap = Join-Path $PSScriptRoot 'mod\build\libs\echo_entity-1.0.0.jar'
$newPredictor = Join-Path $PSScriptRoot 'libs\player-predictor-1.0.0.jar'

# A running game locks its jars: opening for write fails before anything is changed.
foreach ($f in @($goap, $predictor, $old)) {
    if (Test-Path $f) { try { [IO.File]::Open($f, 'Open', 'ReadWrite', 'None').Close() } catch { throw "Close Minecraft first: $f is in use." } }
}
if ($Remove) {
    if (Test-Path $goap) { Remove-Item $goap }
    if (Test-Path $backup) { Move-Item $backup $predictor -Force }
    if ((Test-Path $oldBackup) -and -not (Test-Path $old)) { Move-Item $oldBackup $old }
    'Removed GOAP mod, restored LastNative and previous PlayerPredictor.'
    return
}
foreach ($f in @($newGoap, $newPredictor)) { if (-not (Test-Path $f)) { throw "Build output missing: $f" } }
if ((Test-Path $predictor) -and -not (Test-Path $backup)) { Copy-Item $predictor $backup }
Copy-Item $newPredictor $predictor -Force
Copy-Item $newGoap $goap -Force
if (Test-Path $old) { Move-Item $old $oldBackup -Force }
"Installed. Old LastNative and PlayerPredictor jars saved as *.before-goap. Undo with: .\install.ps1 -Remove"
