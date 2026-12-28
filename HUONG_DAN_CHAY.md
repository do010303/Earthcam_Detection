# Hướng dẫn chạy

Chương trình đếm người đi bộ qua vạch trên camera EarthCam Songridan-gil, tách riêng hai chiều. Dùng cho Windows 10/11. Model đã train có sẵn trong repo, không cần train lại.

## 1. Cài phần mềm cần có (một lần)

Mở PowerShell, chạy từng dòng. Máy có sẵn thứ nào thì bỏ qua dòng đó:

```powershell
winget install Git.Git
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```

**Đóng PowerShell rồi mở lại** để máy nhận các phần mềm vừa cài.

## 2. Tải code

```powershell
git clone -b pipeline-windows https://github.com/do010303/Earthcam_Detection.git
cd Earthcam_Detection
```

Nên đặt ở thư mục có đường dẫn ngắn, không dấu tiếng Việt, không nằm trong OneDrive. Ví dụ `D:\`.

## 3. Cài thư viện (một lần)

**Máy có card NVIDIA** (nên dùng; cần khoảng 6 GB ổ đĩa, 10–20 phút):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
```

Cài đúng thì thấy `CUDA True` và 14 dòng `OK`.

**Máy không có card NVIDIA** (vẫn chạy được nhưng chậm):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests\test_counter.py
```

Cài đúng thì thấy 14 dòng `OK`.

## 4. Lấy video

Quay 3 phút trực tiếp từ camera:

```powershell
.\.venv\Scripts\python.exe src\capture.py stream --cam songridan --minutes 3
```

Video nằm trong `data\raw\songridan\`, tên file kết thúc bằng `_p01.mkv`. Đã có sẵn video thì bỏ qua bước này.

## 5. Đếm

```powershell
.\.venv\Scripts\python.exe src\app.py
```

1. Bấm **Chon video**, chọn file video.
2. **Video quay bằng bước 4: bỏ qua nút Dat vach**, vạch có sẵn đã đúng chỗ. Chỉ khi video là **quay màn hình** (có viền hoặc thanh trình duyệt) mới bấm **Dat vach**: kéo chuột khoanh **toàn bộ khung hình camera** (không khoanh riêng chỗ vạch qua đường), ENTER, kiểm tra vạch đỏ nằm giữa vạch qua đường, rồi ENTER lần nữa để lưu.
3. Bấm **Dem**. Nếu app hỏi "Video nay chua co vach rieng", chọn **Yes** với video quay bằng bước 4.
4. Chờ chạy xong, số đếm từng chiều hiện trong app. Trong cửa sổ video: phím cách để tạm dừng, `q` để dừng hẳn.

Muốn chạy bằng lệnh thay cho app:

```powershell
.\.venv\Scripts\python.exe src\run.py "duong_dan_video.mkv" --model runs\train\s960\weights\best.pt --show
```

## 6. Xem kết quả

Bấm **Mo thu muc ket qua**, hoặc mở `runs\count\<tên video>\`:

| File | Nội dung |
|---|---|
| `<tên video>_out.mp4` | Video có khung người, vạch và số đếm |
| `events.csv` | Thời điểm và chiều của từng lượt qua vạch |
| `summary.json` | Tổng số đếm từng chiều |

`toi_nha_hang` là chiều đi tới nhà hàng, `ve_quan_ca_phe` là chiều về quán cà phê.

## Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `Chua co ffmpeg/ffprobe trong PATH` | Đóng PowerShell, mở lại. Vẫn lỗi thì chạy lại `winget install Gyan.FFmpeg` |
| `CUDA False` | Cập nhật driver NVIDIA rồi chạy lại `setup_windows.ps1` |
| Vạch đỏ nằm sai chỗ | Xoá file `<tên video>.mkv.scene.json` nằm cạnh video để dùng lại vạch mặc định |
| `Camera dang offline` | Camera đang tắt, thử lại sau hoặc dùng video có sẵn |
| Hết bộ nhớ GPU (`CUDA out of memory`) | Tắt bớt phần mềm đang dùng card đồ họa rồi chạy lại |
