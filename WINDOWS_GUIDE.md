# Chuyển project sang Windows

Gói zip đã chứa sẵn mọi thứ để làm tiếp trên Windows: code, lịch sử git, dữ liệu đã quay (`data/`), trọng số `yolo26s.pt` (model chính) và `yolo26x.pt` (dùng để gán nhãn), cùng video kết quả chạy thử. Gói **không** chứa `.venv`, vì môi trường Python của Linux không dùng được trên Windows. Script cài đặt sẽ tạo lại môi trường này.

## 1. Chép zip sang Windows

- File: `Earthcam_windows_<ngày>.zip`, khoảng 190 MB, nằm ở thư mục `2026.1/AIandApp/` trên máy Linux.
- Chép qua USB hoặc ổ cứng ngoài. Định dạng FAT32, exFAT hay NTFS đều được, vì file nhỏ hơn 4 GB.

## 2. Chuẩn bị máy Windows (làm một lần)

| Cần | Cách cài | Ghi chú |
|---|---|---|
| Driver NVIDIA | GeForce Experience hoặc nvidia.com | **Không** cần cài CUDA Toolkit, PyTorch đã kèm sẵn |
| Python 3.11 | python.org → Windows installer 64-bit | **Tick "Add python.exe to PATH"** ở màn hình đầu tiên |
| ffmpeg | Script tự cài bằng `winget` | Hoặc tự cài: `winget install Gyan.FFmpeg` |
| Git (tuỳ chọn) | `winget install Git.Git` | Cần nếu muốn commit hoặc push từ Windows |

Ổ đĩa cần còn trống **ít nhất 30 GB**: khoảng 6 GB cho môi trường, phần còn lại cho video quay.

## 3. Giải nén

1. Chuột phải vào file zip, chọn **Extract All…**, chọn nơi giải nén là `C:\` (hoặc `D:\`).
2. Kết quả là thư mục `C:\Earthcam\`. Trong đó phải thấy ngay `src\`, `data\`, `setup_windows.ps1`, không bị lồng thêm một thư mục con nữa.

Nên đặt ở `C:\Earthcam` hoặc `D:\Earthcam`. **Tránh** Desktop, Documents và thư mục OneDrive: OneDrive sẽ đồng bộ hàng GB video, và đường dẫn dài hoặc có dấu tiếng Việt dễ làm lỗi ffmpeg hay OpenCV.

## 4. Chạy script cài đặt

Mở thư mục `C:\Earthcam` trong File Explorer, bấm vào thanh địa chỉ, gõ `powershell` rồi Enter. Một cửa sổ PowerShell sẽ mở sẵn tại đúng thư mục. Chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
```

Script làm 6 bước, mất khoảng 10–20 phút, phần lâu nhất là tải PyTorch (khoảng 2.5 GB):

1. Kiểm tra GPU: phải thấy dòng `NVIDIA GeForce RTX 3060 Laptop GPU, ..., 6144 MiB`.
2. ffmpeg: nếu chưa có, script tự cài rồi dừng lại. **Đóng PowerShell, mở lại, rồi chạy lại lệnh trên.**
3. Tìm Python 3.10–3.12.
4. Tạo `.venv`, cài PyTorch CUDA và thư viện.
5. In phiên bản thư viện và chạy test luật đếm. Phải thấy **`CUDA True`** và **11 dòng `OK`**.
6. Chạy thử đếm 20 giây trên clip khảo sát bằng GPU. Phải thấy dòng có số đếm và tốc độ fps.

Chạy lại script nhiều lần không sao: bước nào đã xong sẽ được bỏ qua.

Cho phép kích hoạt môi trường ảo (làm một lần):
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
Sau này, mỗi lần mở PowerShell mới:
```powershell
cd C:\Earthcam
.\.venv\Scripts\activate
```

## 5. Kiểm tra sau khi cài

```powershell
python src\run.py data\raw\songridan\songridan_20261006_154548_stream_chieu_khaosat_p01.mkv --end 60 --show --half
```
Một cửa sổ video hiện ra có box, ID, vạch đỏ và bộ đếm. Bấm `q` để dừng. So sánh với kết quả đã chạy trên Linux ở `runs\count\songridan_20261006_154548_stream_chieu_khaosat_p01\` (video `ketqua_h264.mp4` và `events.csv`). Trong 60 giây đầu, Linux đếm được 5 lượt: "về quán cà phê" 2, "tới nhà hàng" 3. Trên Windows kết quả phải giống hoặc gần giống.

Thử tiếp các công cụ có cửa sổ (trên Linux mới chỉ thử ở mức khởi động):
```powershell
python src\scene.py data\raw\songridan\songridan_20261006_154548_stream_chieu_khaosat_p01.mkv
python src\app.py
```

Trong VS Code: mở thư mục `C:\Earthcam`, bấm `Ctrl+Shift+P`, chọn "Python: Select Interpreter", rồi chọn `.venv\Scripts\python.exe`.

## 6. Thử quay màn hình

Trước khi quay:
- Cắm sạc, chọn chế độ hiệu năng cao. Tắt chế độ ngủ khi cắm sạc: `powercfg /change standby-timeout-ac 0`.
- Bật **Do Not Disturb** để thông báo không bị quay vào video.
- Tạm dừng Windows Update 2 tuần (Settings → Windows Update → Pause).
- Settings → Display → Scale: **100%**.
- Mở Chrome, vào trang camera Songridan, bật trình phát toàn màn hình.

```powershell
python src\capture.py screen --cam songridan --minutes 1 --delay 10
```
Trong 10 giây đếm ngược, chuyển sang Chrome và bật toàn màn hình. Quay xong, mở file `.mkv` trong `data\raw\songridan\` để xem. **Nếu hình bị đen**: vào Chrome → Settings → System, tắt "Use graphics acceleration when available", khởi động lại Chrome rồi quay lại.

Sau đó làm theo bảng quy trình trong README.md và lịch ở mục 9 của PLAN.md.

## 7. Git trên Windows

Lịch sử git có sẵn trong zip, đang ở nhánh `pipeline-windows`. Chạy một lần để Windows không báo sai rằng mọi file đều bị sửa do khác ký tự xuống dòng:
```powershell
git config core.autocrlf false
git status          # phai sach, chi co the thay .venv/ data/ runs/ bi bo qua
```
Muốn push từ Windows thì cần cài SSH key cho GitHub trên máy Windows, hoặc đổi remote sang HTTPS: `git remote set-url origin https://github.com/do010303/Earthcam_Detection.git`.

## 8. Mang dữ liệu ngược về (nếu cần)

Video quay và nhãn nằm trong `data\`, không đưa lên git. Để chuyển sang máy khác, chuột phải vào thư mục `data`, chọn **Send to → Compressed (zipped) folder**. Video đã nén H.264 nên zip gần như không nhỏ đi, chỉ tiện chép thành một file.

## 9. Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `running scripts is disabled on this system` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ffmpeg is not recognized` sau khi cài | Đóng mở lại PowerShell. Vẫn lỗi thì đăng xuất Windows rồi vào lại |
| `CUDA False` | Cập nhật driver NVIDIA. Chạy lại script (script sẽ cài lại PyTorch bản CUDA) |
| `CUDA out of memory` khi train | `python src\train.py ... --batch 4` |
| Train bị treo ở bước đầu | `--workers 0` hoặc `--workers 1` |
| Video quay bị đen | Tắt graphics acceleration trong Chrome (mục 6) |
| Toạ độ vạch lệch hoặc cửa sổ chọn vùng bị phóng to | Đặt Display scale 100% |
| Cửa sổ OpenCV không hiện, hoặc chương trình đứng | Bấm vào cửa sổ video rồi mới bấm phím. Đóng bằng `q`, đừng bấm dấu X |
