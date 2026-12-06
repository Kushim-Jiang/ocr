# Start the local missing-structure IDS annotator.
# Worklist = whatever annotate/build_items.py last wrote (currently T 283 + P 3).
#   .\annotate\run.ps1           # http://127.0.0.1:8765
#   .\annotate\run.ps1 -Port 9000
# Switch groups by re-running build_items.py --groups ... (see README).
# NOTE: keep this file ASCII-only — Windows PowerShell 5.1 reads a BOM-less .ps1
# as ANSI, and a trailing Chinese byte swallows the newline (the param block dies).
param([int]$Port = 8765)

$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$py = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
& $py (Join-Path $PSScriptRoot 'server.py') --port $Port
