# Offline checks for run.ps1 -AutoScale helpers (functions pulled out via the AST; run.ps1 is not executed),
# plus one read-only live temperature read from localhost:8085 (LibreHardwareMonitor) and nvidia-smi.
# Run: powershell -NoProfile -ExecutionPolicy Bypass -File test_scale.ps1
$ErrorActionPreference = 'Stop'
$runPath = Join-Path $PSScriptRoot 'run.ps1'
$errs = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($runPath, [ref]$null, [ref]$errs)
if ($errs.Count) { throw "run.ps1 parse errors: $($errs | Out-String)" }
"run.ps1 parses cleanly"
$script:pass = 0; $script:fail = 0
function Check([string]$name, $got, $want) { if ("$got" -eq "$want") { $script:pass++ } else { $script:fail++; "FAIL ${name}: got '$got' want '$want'" } }

$names = @('Get-ScaleAction', 'Read-Temp', 'Get-Sensor', 'Get-Temps', 'Format-Temp')
foreach ($f in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) {
    if ($f.Name -in $names) { . ([scriptblock]::Create($f.Extent.Text)) }
}
$missing = @($names | Where-Object { -not (Get-Command $_ -ErrorAction SilentlyContinue) })
Check 'functions extracted' $missing.Count 0

# params: -AutoScale switch and -MaxWorkers default 6
$pb = $ast.ParamBlock.Parameters
Check 'AutoScale param' (@($pb | Where-Object { $_.Name.VariablePath.UserPath -eq 'AutoScale' }).Count) 1
$mw = $pb | Where-Object { $_.Name.VariablePath.UserPath -eq 'MaxWorkers' }
Check 'MaxWorkers default' $mw.DefaultValue.Value 6

# Get-ScaleAction: temp, hasCpu, running, coolSeconds, sinceChangeSeconds, cap -> expected
$cases = @(
    @($null, $true, 3, 999, 999, 6, 'keep'),
    @($null, $true, 0, 999, 999, 6, 'keep'),
    @($null, $false, 0, 999, 999, 6, 'keep'),
    @(85, $true, 3, 0, 999, 6, 'stopall'),
    @(85, $true, 0, 0, 0, 6, 'stopall'),
    @(90, $false, 2, 0, 500, 4, 'stopall'),
    @(84.9, $true, 3, 0, 120, 6, 'remove'),
    @(84, $true, 0, 0, 500, 6, 'keep'),
    @(78, $true, 3, 0, 120, 6, 'remove'),
    @(78, $true, 3, 0, 119, 6, 'keep'),
    @(78, $true, 0, 0, 500, 6, 'keep'),
    @(77.9, $true, 3, 0, 500, 6, 'keep'),
    @(74, $true, 1, 999, 999, 6, 'keep'),
    @(70, $true, 0, 999, 999, 6, 'keep'),
    @(70, $true, 1, 999, 999, 6, 'keep'),
    @(69.9, $true, 0, 180, 0, 6, 'add'),
    @(69.9, $true, 0, 179, 0, 6, 'keep'),
    @(65, $true, 2, 180, 300, 6, 'add'),
    @(65, $true, 2, 180, 299, 6, 'keep'),
    @(65, $true, 2, 179, 300, 6, 'keep'),
    @(65, $true, 5, 180, 300, 6, 'add'),
    @(65, $true, 6, 180, 300, 6, 'keep'),
    @(65, $true, 4, 180, 300, 4, 'keep'),
    @(65, $true, 0, 0, 999, 6, 'keep'),
    @(65, $false, 4, 180, 300, 6, 'keep'),
    @(65, $false, 3, 180, 300, 6, 'add'),
    @(65, $false, 0, 180, 0, 6, 'add'),
    @(60, $false, 3, 179, 999, 6, 'keep')
)
foreach ($c in $cases) {
    $got = Get-ScaleAction $c[0] $c[1] $c[2] $c[3] $c[4] $c[5]
    Check "ScaleAction temp=$($c[0]) cpu=$($c[1]) run=$($c[2]) cool=$($c[3]) since=$($c[4]) cap=$($c[5])" $got $c[6]
}

# Read-Temp: comma decimal, leading number, "-" or missing means unknown
$deg = [char]0xB0
Check 'comma 53,0' (Read-Temp "53,0 $($deg)C") 53
Check 'comma 100,5' (Read-Temp "100,5 $($deg)C") 100.5
Check 'negative -3,5' (Read-Temp "-3,5 $($deg)C") -3.5
Check 'plain 47' (Read-Temp "  47 $($deg)C") 47
Check 'dash unknown' (Read-Temp '-') $null
Check 'empty unknown' (Read-Temp '') $null
Check 'null unknown' (Read-Temp $null) $null
Check 'text unknown' (Read-Temp 'n/a') $null

# Get-Sensor on a fake LHM tree: CPU and GPU lookup by hardware pattern, group and sensor name
$tree = [pscustomobject]@{ Children = @([pscustomobject]@{ Children = @(
    [pscustomobject]@{ Text = 'Intel Core i7-12700'; Children = @([pscustomobject]@{ Text = 'Temperatures'; Children = @([pscustomobject]@{ Text = 'CPU Package'; Value = "71,5 $($deg)C" }) }) },
    [pscustomobject]@{ Text = 'NVIDIA GeForce RTX 3080'; Children = @([pscustomobject]@{ Text = 'Temperatures'; Children = @([pscustomobject]@{ Text = 'GPU Core'; Value = '-' }) }) }) }) }
Check 'fake cpu' (Read-Temp (Get-Sensor $tree 'Intel|AMD Ryzen' 'CPU Package')) 71.5
Check 'fake gpu unavailable' (Read-Temp (Get-Sensor $tree 'NVIDIA|Radeon' 'GPU Core')) $null
Check 'fake no ryzen' (Get-Sensor $tree 'AMD Ryzen' 'CPU Package') $null

"offline: $script:pass passed, $script:fail failed"

# Live, read-only: LHM on localhost:8085 and nvidia-smi
try { $null = Invoke-RestMethod 'http://localhost:8085/data.json' -TimeoutSec 5; "live: LHM reachable on localhost:8085" } catch { "live: LHM not reachable on localhost:8085 ($($_.Exception.Message))" }
$t = Get-Temps
"live: CPU $(Format-Temp $t.Cpu), GPU $(Format-Temp $t.Gpu) (GPU from LHM, nvidia-smi fallback)"
if ($script:fail) { exit 1 }
