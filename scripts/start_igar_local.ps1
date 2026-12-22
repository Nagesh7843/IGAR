# Start IGAR local PC stack (pure CPU offline mode, no Docker required)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

$env:PYTHONPATH = "$Root\igar-ranker-core;$Root\target-lab;$Root\igar-backend"

Write-Host "Starting Target Lab on http://127.0.0.1:8010 ..."
Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "gateway_app.main:app", "--host", "127.0.0.1", "--port", "8010" -WorkingDirectory "$Root\target-lab"

Write-Host "Starting IGAR Backend on http://127.0.0.1:8000 ..."
Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory "$Root\igar-backend"

Write-Host "To launch Yaak Desktop/Web UI:"
Write-Host "  cd $Root\vendor\yaak"
Write-Host "  npm install"
Write-Host "  npm run bootstrap"
Write-Host "  npm start   (or: `$env:YAAK_TARGET='web'; npm run dev --workspace @yaakapp/yaak-client)"
