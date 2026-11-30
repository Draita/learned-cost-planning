# Headless Echoes Arena sweep. Usage: tools\arena\run.ps1 [-Config tools\arena\sweep.json] [-Out build\arena\sweep] [-Seeds 200] [-Only baseline]
# Rows: <Out>\<variant>.jsonl (CraftGround row names) ; table: <Out>\summary.md ; deeper: python tools\arena\aggregate.py <Out>
param([string]$Config = 'tools\arena\sweep.json', [string]$Out = 'build\arena\sweep', [int]$Seeds = 0, [string]$Only = '', [string]$InitScript = '')
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $env:JAVA_HOME) { $env:JAVA_HOME = 'C:\Program Files\Eclipse Adoptium\jdk-21.0.11.10-hotspot' }
$jvm = @()
if ($Seeds -gt 0) { $jvm += "-Darena.seeds=$Seeds" }
if ($Only) { $jvm += "-Darena.only=$Only" }
$init = @()
if ($InitScript) { $init = @('-I', $InitScript) }
Push-Location $root
try { & .\gradlew.bat -q @init :arena:arena "-Parena.jvm=$($jvm -join ' ')" "--args=$Config $Out" } finally { Pop-Location }
exit $LASTEXITCODE
