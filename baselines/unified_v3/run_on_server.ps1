<#
SpecAgent unified 5 ML + 5 DL + 5 LLM baselines (v3) -- one-command launcher (Windows / pwsh).

  .\run_on_server.ps1 --check            discover assets -> manifest + 1 smoke request per LLM slot
  .\run_on_server.ps1 --stage1 [--bg]    Blocks A-D, all ML (multi-core) + DL (GPU); foreground unless --bg
  .\run_on_server.ps1 --stage2 [--fg]    Blocks A-D, 5 LLMs concurrently in the BACKGROUND; live STATUS.txt
  .\run_on_server.ps1 --status | --report | --pack | --stop
Options: --repo-root DIR  --device auto|cpu|cuda:0  --python PY  --out DIR  -- <extra args>
(-Check / -Stage1 ... spellings are accepted as well.)
Optional llm_keys.env next to this script (KEY=VALUE lines) is loaded into the process environment.
#>
$ErrorActionPreference = 'Stop'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = if ($env:PYTHON) { $env:PYTHON } else { 'python' }
$RepoRoot = if ($env:REPO_ROOT) { $env:REPO_ROOT } else { Split-Path -Parent $Here }
$Device = if ($env:BASELINE_DEVICE) { $env:BASELINE_DEVICE } else { 'auto' }
$Out = $env:OUT_DIR
$Action = $null; $Bg = $null; $Extra = @()

$i = 0
while ($i -lt $args.Count) {
    $a = [string]$args[$i]
    switch -Regex ($a) {
        '^--?(check|stage1|stage2|status|report|pack|stop|discover)$' { $Action = $Matches[1].ToLower(); $i++; continue }
        '^--?bg$' { $Bg = $true; $i++; continue }
        '^--?fg$' { $Bg = $false; $i++; continue }
        '^--?repo-?root$' { $RepoRoot = $args[$i + 1]; $i += 2; continue }
        '^--?device$' { $Device = $args[$i + 1]; $i += 2; continue }
        '^--?python$' { $Py = $args[$i + 1]; $i += 2; continue }
        '^--?out$' { $Out = $args[$i + 1]; $i += 2; continue }
        '^--$' { $Extra += $args[($i + 1)..($args.Count - 1)]; $i = $args.Count; continue }
        default { $Extra += $a; $i++ }
    }
}
if (-not $Action) { Get-Content $MyInvocation.MyCommand.Path -TotalCount 10 | Select-Object -Skip 1; exit 2 }
$RepoRoot = (Resolve-Path $RepoRoot).Path
if (-not $Out) { $Out = Join-Path $RepoRoot 'baseline_outputs_v3_unified' }
New-Item -ItemType Directory -Force -Path (Join-Path $Out 'logs') | Out-Null
$KeyFile = Join-Path $Here 'llm_keys.env'
if (Test-Path $KeyFile) {
    Get-Content $KeyFile | ForEach-Object {
        if ($_ -match '^\s*(export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
            [Environment]::SetEnvironmentVariable($Matches[2], $Matches[3].Trim('"').Trim("'"), 'Process')
        }
    }
}
$env:PYTHONUNBUFFERED = '1'; $env:PYTHONDONTWRITEBYTECODE = '1'; $env:PYTHONIOENCODING = 'utf-8'
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$Run = Join-Path $Here 'run_all_benchmarks.py'
$Common = @('--repo-root', $RepoRoot, '--out', $Out)
$OnWindows = ($env:OS -eq 'Windows_NT')

function Quote([string]$s) { if ($s -match '[\s"]') { '"' + ($s -replace '"', '\"') + '"' } else { $s } }

function Start-Bg([string]$Name, [string[]]$ArgList) {
    $log = Join-Path $Out "logs\$($Name)_$Stamp.log"
    $err = Join-Path $Out "logs\$($Name)_$Stamp.err.log"
    $argString = ($ArgList | ForEach-Object { Quote $_ }) -join ' '
    $p = if ($OnWindows) {
        Start-Process -FilePath $Py -ArgumentList $argString -RedirectStandardOutput $log -RedirectStandardError $err -WindowStyle Hidden -PassThru
    } else {
        Start-Process -FilePath $Py -ArgumentList $argString -RedirectStandardOutput $log -RedirectStandardError $err -NoNewWindow -PassThru
    }
    Set-Content -Path (Join-Path $Out "$Name.pid") -Value $p.Id
    Write-Host "$Name started in background: PID $($p.Id)"
    Write-Host "  log    : $log"
    Write-Host "  status : .\run_on_server.ps1 --status"
}

switch ($Action) {
    'discover' { & $Py -u -B (Join-Path $Here 'discover_assets.py') --repo-root $RepoRoot --out (Join-Path $Out 'manifest_discovered.json') }
    'check' {
        Write-Host '== environment'
        & $Py -c "import sys;print('python',sys.version.split()[0]);import importlib
for m in ('numpy','scipy','sklearn','pandas','torch','yaml'):
    try: print(m, getattr(importlib.import_module(m),'__version__','ok'))
    except Exception as e: print(m,'MISSING',e)
try:
    import torch;print('cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
except Exception: pass"
        Write-Host '== asset discovery'
        & $Py -u -B (Join-Path $Here 'discover_assets.py') --repo-root $RepoRoot --out (Join-Path $Out 'manifest_discovered.json')
        Write-Host '== LLM smoke test (1 request per slot)'
        & $Py -u -B $Run --stage llm_smoke @Common @Extra
        if ($LASTEXITCODE -ne 0) { Write-Host "!! at least one LLM slot failed the smoke test -> see $Out\LLM_SMOKE.json" }
        exit 0
    }
    'stage1' {
        $a = @('-u', '-B', $Run, '--stage', 'ml_dl') + $Common + @('--device', $Device) + $Extra
        if ($Bg -eq $true) { Start-Bg 'stage1' $a } else { & $Py @a 2>&1 | Tee-Object -FilePath (Join-Path $Out "logs\stage1_$Stamp.log") }
    }
    'stage2' {
        $a = @('-u', '-B', $Run, '--stage', 'llm') + $Common + $Extra
        if ($Bg -eq $false) { & $Py @a 2>&1 | Tee-Object -FilePath (Join-Path $Out "logs\stage2_$Stamp.log") } else { Start-Bg 'stage2' $a }
    }
    'status' {
        $s = Join-Path $Out 'STATUS.txt'
        if (Test-Path $s) { Get-Content $s } else { Write-Host 'no STATUS.txt yet' }
        foreach ($n in 'stage1', 'stage2') {
            $pf = Join-Path $Out "$n.pid"
            if (Test-Path $pf) {
                $id = [int](Get-Content $pf)
                if (Get-Process -Id $id -ErrorAction SilentlyContinue) { Write-Host "${n}: RUNNING (PID $id)" } else { Write-Host "${n}: not running (last PID $id)" }
            }
        }
    }
    'report' { & $Py -u -B $Run --stage report @Common @Extra }
    'pack' {
        & $Py -u -B $Run --stage report @Common @Extra
        & $Py -u -B (Join-Path $Here 'pack_results.py') --out $Out
    }
    'stop' {
        foreach ($n in 'stage1', 'stage2') {
            $pf = Join-Path $Out "$n.pid"
            if (Test-Path $pf) {
                $id = [int](Get-Content $pf)
                if (Get-Process -Id $id -ErrorAction SilentlyContinue) { Stop-Process -Id $id; Write-Host "stopped $n (checkpoints kept; re-run to resume)" }
            }
        }
    }
}
