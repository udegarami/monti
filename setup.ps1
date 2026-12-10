$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if (-not (Test-Path 'config.yaml')) {
    Copy-Item -LiteralPath 'config.example.yaml' -Destination 'config.yaml'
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
