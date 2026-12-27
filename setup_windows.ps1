# Cai moi truong cho project tren Windows. Mo PowerShell tai thu muc project roi chay:
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# Can co san: driver NVIDIA, Python 3.10-3.12 (python.org, tick "Add python.exe to PATH"), Internet.
# Chay lai nhieu lan khong sao: buoc nao xong roi se bo qua.
$ErrorActionPreference = "Continue"   # PowerShell 5.1: "Stop" bien canh bao stderr cua pip thanh loi
Set-Location $PSScriptRoot

function Step($t) { Write-Host "`n== $t" -ForegroundColor Cyan }

Step "1/6 GPU"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Host "Khong thay nvidia-smi: cai driver NVIDIA moi nhat truoc." -ForegroundColor Red; exit 1
}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

Step "2/6 ffmpeg"
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    Write-Host "Da cai ffmpeg. DONG PowerShell, mo lai, roi chay lai script nay." -ForegroundColor Yellow
    exit 0
}
(ffmpeg -version | Select-Object -First 1)

Step "3/6 Python"
$py = $null
foreach ($v in "3.11", "3.12", "3.10") {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py "-$v" -c "import sys" *> $null
        if ($LASTEXITCODE -eq 0) { $py = @("py", "-$v"); break }
    }
}
if (-not $py) {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $ver = & python -c "import sys; print('%d.%d' % sys.version_info[:2])"
        if ($ver -in "3.10", "3.11", "3.12") { $py = @("python") }
    }
}
if (-not $py) { Write-Host "Chua co Python 3.10-3.12. Cai Python 3.11 tu python.org roi chay lai." -ForegroundColor Red; exit 1 }
Write-Host "Dung: $($py -join ' ')"

Step "4/6 Moi truong ao .venv"
if (-not (Test-Path .venv\Scripts\python.exe)) {
    if ($py.Count -gt 1) { & $py[0] $py[1] -m venv .venv } else { & $py[0] -m venv .venv }
    if (-not (Test-Path .venv\Scripts\python.exe)) { Write-Host "Tao .venv that bai." -ForegroundColor Red; exit 1 }
}
$vpy = ".\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
& $vpy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Cai thu vien loi (xem thong bao phia tren)." -ForegroundColor Red; exit 1 }
# Cai torch CUDA SAU requirements: pip tu PyPI chi co ban CPU tren Windows va se de len ban CUDA.
& $vpy -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Cai PyTorch CUDA (~2.5 GB, mat vai phut)..."
    & $vpy -m pip install --force-reinstall --no-deps torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
    if ($LASTEXITCODE -ne 0) { Write-Host "Cai PyTorch loi (xem thong bao phia tren)." -ForegroundColor Red; exit 1 }
}

Step "5/6 Kiem tra thu vien va luat dem"
& $vpy -c "import torch, ultralytics, cv2; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA', ok, '|', torch.cuda.get_device_name(0) if ok else 'KHONG CO GPU'); print('ultralytics', ultralytics.__version__, '| opencv', cv2.__version__)"
& $vpy tests\test_counter.py
if ($LASTEXITCODE -ne 0) { Write-Host "Test luat dem loi." -ForegroundColor Red; exit 1 }
foreach ($w in "yolo26s.pt", "yolo26x.pt") {
    if (Test-Path $w) { Write-Host "Co $w" } else { Write-Host "Chua co $w (se tu tai khi chay lan dau)" -ForegroundColor Yellow }
}

Step "6/6 Chay thu pipeline 20 giay tren GPU"
$clip = Get-ChildItem data\raw\songridan\*_p01.mkv -ErrorAction SilentlyContinue | Select-Object -First 1
if ($clip) {
    & $vpy src\run.py $clip.FullName --end 20 --half --tag _kiemtra_windows
    Write-Host "Ket qua: runs\count\$($clip.BaseName)_kiemtra_windows\" -ForegroundColor Green
} else {
    Write-Host "Khong thay clip trong data\raw\songridan, bo qua buoc chay thu." -ForegroundColor Yellow
}

Write-Host "`nXONG. Moi lan mo PowerShell moi, vao thu muc project roi go:  .\.venv\Scripts\activate" -ForegroundColor Green
Write-Host "(Neu bao loi 'running scripts is disabled': Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)"
