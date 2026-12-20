$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$python = '.neon-venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Führe zuerst setup-neon.ps1 aus.' }

& $python -u neon/vlm_server.py
exit $LASTEXITCODE
