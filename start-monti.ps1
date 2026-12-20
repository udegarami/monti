param([switch]$GroundedQwen)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = '.venv/Scripts/python.exe'
if (-not (Test-Path $python)) { throw 'Run setup.ps1 first.' }
if (-not (Test-Path 'config.yaml')) { throw 'Copy config.example.yaml to config.yaml and configure ArangoDB.' }
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { throw 'Install FFmpeg and open a new PowerShell window.' }
if (-not (Test-Path 'Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v2.3-mark/network.trt')) {
    throw 'Run setup.ps1 to build the Audio2Face engine for this PC.'
}
$env:MONTI_BROWSER_AVATAR = '1'
if (-not $env:MONTI_CAMERA_STATE_DIR) {
    $env:MONTI_CAMERA_STATE_DIR = Join-Path $PSScriptRoot 'camera-state'
}
$env:MONTI_GROUNDED_QWEN = if ($GroundedQwen) { '1' } else { '0' }
& $python -m flask --app server run --host 127.0.0.1 --port 8766
exit $LASTEXITCODE
