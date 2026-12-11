# Cai moi truong cho project tren Windows. Chay trong PowerShell tai thu muc project:
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   (mot lan)
#   .\setup_windows.ps1
# Can co san: driver NVIDIA moi, Python 3.11 (python.org, tick "Add to PATH").
$ErrorActionPreference = "Stop"

Write-Host "== Kiem tra GPU" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

Write-Host "== ffmpeg" -ForegroundColor Cyan
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    Write-Host "Da cai ffmpeg. MO LAI PowerShell roi chay lai script nay." -ForegroundColor Yellow
    exit 0
}
ffmpeg -version | Select-Object -First 1

Write-Host "== Moi truong ao .venv" -ForegroundColor Cyan
if (-not (Test-Path .venv)) { py -3.11 -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "== Kiem tra" -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -c "import torch, ultralytics, cv2; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''); print('ultralytics', ultralytics.__version__, 'opencv', cv2.__version__)"
& .\.venv\Scripts\python.exe tests\test_counter.py

Write-Host "`nXong. Moi lan mo PowerShell moi: .\.venv\Scripts\activate" -ForegroundColor Green
