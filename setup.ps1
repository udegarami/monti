param([string]$Audio2FaceZip, [string]$Audio2FaceUrl, [string]$Audio2FaceDirectory)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if (-not (Test-Path 'Audio2Face-3D-SDK')) {
    if ($Audio2FaceUrl) {
        $Audio2FaceZip = Join-Path ([System.IO.Path]::GetTempPath()) "monti-audio2face-$([guid]::NewGuid()).zip"
        try {
            Invoke-WebRequest -Uri $Audio2FaceUrl -OutFile $Audio2FaceZip -UseBasicParsing
            Expand-Archive -LiteralPath $Audio2FaceZip -DestinationPath $PSScriptRoot
        } finally {
            if (Test-Path -LiteralPath $Audio2FaceZip) { Remove-Item -LiteralPath $Audio2FaceZip }
        }
    } elseif ($Audio2FaceZip) {
        Expand-Archive -LiteralPath $Audio2FaceZip -DestinationPath $PSScriptRoot
    } elseif ($Audio2FaceDirectory) {
        Copy-Item -LiteralPath $Audio2FaceDirectory -Destination 'Audio2Face-3D-SDK' -Recurse
    } else {
        throw 'Provide the Monti Audio2Face runtime with -Audio2FaceZip or -Audio2FaceUrl. See README.md.'
    }
}

$sdk = 'Audio2Face-3D-SDK'
$exporter = "$sdk/_build/release/audio2face-sdk/source/samples/sample-a2f-executor/monti-export.exe"
if (-not (Test-Path -LiteralPath $exporter)) {
    throw 'The Monti Audio2Face exporter is missing. Use the Monti runtime package described in README.md.'
}

$voiceUrl = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE/thorsten/medium'
$voiceFolder = 'models/piper'
New-Item -ItemType Directory -Path $voiceFolder -Force | Out-Null
foreach ($file in 'de_DE-thorsten-medium.onnx', 'de_DE-thorsten-medium.onnx.json') {
    $voicePath = Join-Path $voiceFolder $file
    if (-not (Test-Path -LiteralPath $voicePath)) {
        Invoke-WebRequest -Uri "$voiceUrl/$file" -OutFile "$voicePath.download" -UseBasicParsing
        Move-Item -LiteralPath "$voicePath.download" -Destination $voicePath
    }
}

if (-not (Test-Path 'config.yaml')) {
    Copy-Item -LiteralPath 'config.example.yaml' -Destination 'config.yaml'
} else {
    $config = Get-Content -LiteralPath 'config.yaml' -Raw
    $updated = $config -replace '(?m)^  voice: de_DE-thorsten-medium(?:\.onnx)?(?=\r?$)', '  voice: models/piper/de_DE-thorsten-medium.onnx'
    if ($updated -ne $config) {
        Set-Content -LiteralPath 'config.yaml' -Value $updated -Encoding utf8 -NoNewline
    }
}

if (-not (Test-Path '.venv/Scripts/python.exe')) {
    py -3.14 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.14 x64, then run setup again.' }
}
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
& $python -m pip install 'torch==2.14.0+cpu' --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Monti Python dependencies could not be installed.' }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Monti Python dependencies are incompatible.' }

$cuda = if ($env:CUDA_PATH_V12_9) { $env:CUDA_PATH_V12_9 } else { 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9' }
if (-not (Test-Path "$cuda/bin/cudart64_12.dll")) { throw 'Install the CUDA 12.9 Toolkit first.' }
$trt = (Resolve-Path 'Audio2Face-3D-SDK/TensorRT-10.13.0.35').Path
$model = (Resolve-Path 'Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v2.3-mark').Path
$env:PATH = "$trt/lib;$trt/bin;$cuda/bin;$env:PATH"
$engine = Join-Path $model 'network.trt'
if (-not (Test-Path $engine)) {
    $pending = Join-Path $model 'network-building.trt'
    & "$trt/bin/trtexec.exe" "--onnx=$model/network.onnx" "--saveEngine=$pending" --skipInference --device=0 --memPoolSize=tacticSharedMem:0.046875 --minShapes=input:1x1x8320,emotion:1x1x26 --optShapes=input:8x1x8320,emotion:8x1x26 --maxShapes=input:128x1x8320,emotion:128x1x26
    if ($LASTEXITCODE -ne 0) { throw 'TensorRT could not build the engine on this GPU.' }
    Move-Item -LiteralPath $pending -Destination $engine
}
Write-Host 'Monti setup complete. Configure ArangoDB in config.yaml and follow README.md to start Monti.'
