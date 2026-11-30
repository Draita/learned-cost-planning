# Runs scenarios.py in the last-native-craftground image. Usage: scenarios.ps1 [-Scenario productive|combat|population|territory|learning|empty|all] [-Variant n4] [-Ticks 1200]
# Results: build\craftground\results\<scenario>.jsonl ; table: python tools\craftground\aggregate.py
param([string]$Scenario = 'all', [string]$Variant = '', [int]$Ticks = 1200, [int]$Sample = 200, [string]$Mods)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$mods = if ($Mods) { (Resolve-Path $Mods).Path } else { "$root\build\craftground\mods" }
New-Item -ItemType Directory -Force -Path "$root\build\craftground\results" | Out-Null
docker run --rm --init -e ALSOFT_DRIVERS=null -e "SCENARIO=$Scenario" -e "VARIANT=$Variant" -e "TICKS=$Ticks" -e "SAMPLE=$Sample" -e "TRACE=$env:TRACE" `
    -v "${mods}:/input:ro" -v "$root\tools\craftground:/echo:ro" -v "$root\build\craftground\results:/results" `
    --entrypoint sh last-native-craftground -c 'sh /echo/entrypoint.sh xvfb-run -a python -u /echo/scenarios.py; rc=$?; mkdir -p /results/logs; cp /opt/craftground/run/logs/latest.log /results/logs/mc-latest.log 2>/dev/null; exit $rc'
exit $LASTEXITCODE
