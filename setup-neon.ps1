$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$python = '.neon-venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    py -3.12 -m venv .neon-venv
    if ($LASTEXITCODE -ne 0) { throw 'Für Neon wird Python 3.12 x64 benötigt.' }
}

& $python -m pip install -r neon/requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Die Neon-Abhängigkeiten konnten nicht installiert werden.' }
