param(
    [string]$V3Root = "C:\Yang\光谱\specagent_unified_baselines_v3",
    [string]$PythonExe = "C:\Yang\光谱\SpecAgent\envs\specagent_round1_env_v1\python.exe",
    [switch]$Check,
    [switch]$Run,
    [switch]$Pack
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$OutDir = Join-Path $V3Root "specagent_cls_suite_outputs"

if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

if ($Check) {
    & $PythonExe (Join-Path $ScriptDir "run_cls_suite.py") --v3-root $V3Root --out-dir $OutDir --check
}

if ($Run) {
    & $PythonExe (Join-Path $ScriptDir "run_cls_suite.py") --v3-root $V3Root --out-dir $OutDir --run
}

if ($Pack) {
    $ZipOut = Join-Path $V3Root "SpecAgent_ClsSuite_RESULTS.zip"
    if (Test-Path $ZipOut) { Remove-Item $ZipOut -Force }
    Compress-Archive -Path (Join-Path $OutDir "*") -DestinationPath $ZipOut -Force
    Write-Host "[PACK] Created $ZipOut"
}
