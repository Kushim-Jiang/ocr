param([int]$Port = 8766)
$ErrorActionPreference = 'Stop'
$py = Join-Path (Split-Path -Parent $PSScriptRoot) '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = 'python' }
$env:PYTHONIOENCODING = 'utf-8'
& $py (Join-Path $PSScriptRoot 'server.py') --port $Port
