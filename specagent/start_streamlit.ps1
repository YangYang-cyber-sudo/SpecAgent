param([string]$Python = 'python', [int]$Port = 8501)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot
& $Python -c "from webapp.m5_research_preview import m5_candidate; m5_candidate.require_candidate_runtime(); import streamlit; print('Preview runtime ready; Streamlit', streamlit.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'Python, model dependencies, or Streamlit do not satisfy the existing runtime contract.' }
& $Python -m streamlit run (Join-Path $projectRoot 'streamlit_app.py') --global.developmentMode false --server.address 127.0.0.1 --server.port $Port --server.headless true
exit $LASTEXITCODE
