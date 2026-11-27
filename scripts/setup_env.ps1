# Run from PowerShell on Windows. A completed setup writes the tested lockfile.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = ".\.venv\Scripts\python.exe"
function Check-Exit {
    if ($LASTEXITCODE -ne 0) { throw "Setup command failed with exit code $LASTEXITCODE" }
}
if (!(Test-Path $python)) {
    py -3.12 -m venv .venv
    Check-Exit
}
& $python -m pip install --disable-pip-version-check --progress-bar off --upgrade pip setuptools wheel
Check-Exit
& $python -m pip install --progress-bar off --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1 torchvision==0.24.1
Check-Exit
if (Test-Path requirements.txt) {
    & $python -m pip install --progress-bar off -r requirements.txt
} else {
    & $python -m pip install --progress-bar off ultralytics grad-cam pandas matplotlib scikit-learn streamlit onnx onnxruntime opencv-python pyyaml tqdm pytest
}
Check-Exit
& $python -m pip check
Check-Exit
& $python scripts/verify_env.py
Check-Exit
$packages = & $python -m pip freeze
Check-Exit
$packages | Set-Content requirements.txt -Encoding ascii
Write-Output "Phase 1 install verified; requirements.txt saved."
