# Earthcam Detection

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
git clone https://github.com/do010303/Earthcam_Detection.git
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

**Có sẵn 3 video mẫu** trong thư mục `samples\`, mỗi video khoảng 3 phút. Muốn chạy thử ngay thì sang bước 5.

| Video mẫu | Đếm tay: tới nhà hàng / về quán cà phê | Máy đếm |
|---|---|---|
| `mau_1_trua.mkv` | 1 / 1 | 1 / 1 |
| `mau_2_sang.mkv` | 2 / 3 | 2 / 3 |
| `mau_3_dem.mkv` (đông hơn, khó hơn) | 5 / 3 | 5 / 1 |

Muốn video mới thì quay 3 phút trực tiếp từ camera:

```powershell
.\.venv\Scripts\python.exe src\capture.py stream --cam songridan --minutes 3
```

Video nằm trong `data\raw\songridan\`, tên file kết thúc bằng `_p01.mkv`.

## 5. Đếm

```powershell
.\.venv\Scripts\python.exe src\app.py
```

1. **Chọn video** (video mẫu nằm trong `samples\`).
2. Chọn **Weight**. Mặc định đã là model train cho camera này, thường không cần đổi.
3. Bấm **ĐẾM**. Lần đầu mất 10–20 giây để nạp model.

Không cần đặt vạch hay chọn khung: camera cố định nên vạch đã có sẵn.

Trong lúc đếm hoặc sau khi đếm xong, có thể xem lại thoải mái, số đếm không thay đổi:

| Muốn | Nút | Phím |
|---|---|---|
| Dừng / phát tiếp | Dừng hình / Phát tiếp | phím cách |
| Lùi, tới 1 giây | ◀ 1s, 1s ▶ | ← → |
| Lùi, tới 2 giây | ◀◀ 2s, 2s ▶▶ | Shift + ← → |
| Xem nhanh, chậm | 0.5x 1x 2x 4x | 1, 2, 4 |

Chỉ xem được tới chỗ máy đã đếm. Bấm 4x lúc máy đang đếm thì tốc độ xem bị giới hạn bởi tốc độ đếm của máy.

**Cài đặt thêm** (bình thường không cần mở):

- **Chỉ đếm từ giây … đến giây …**: chỉ đếm một đoạn của video. Để trống là đếm cả video.
- **FP16**: cho card NVIDIA tính bằng số 16 bit thay vì 32 bit để chạy nhanh hơn, đỡ tốn bộ nhớ. Cứ để bật.
- **Video quay màn hình: khoanh vùng camera**: chỉ dùng khi video là quay màn hình có dính viền hoặc thanh trình duyệt. Kéo chuột khoanh toàn bộ khung hình camera, ENTER, kiểm tra vạch đỏ nằm giữa vạch qua đường, ENTER lần nữa để lưu.

Muốn chạy bằng lệnh thay cho app:

```powershell
.\.venv\Scripts\python.exe src\run.py "duong_dan_video.mkv" --model runs\train\s960\weights\best.pt --show
```

## 6. Xem kết quả

Bấm **Mở thư mục kết quả**, hoặc mở `runs\count\<tên video>\`:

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
| Vạch đỏ nằm sai chỗ | Cài đặt thêm → **Về vạch mặc định**, rồi đếm lại |
| `Camera dang offline` | Camera đang tắt, thử lại sau hoặc dùng video có sẵn |
| Hết bộ nhớ GPU (`CUDA out of memory`) | Tắt bớt phần mềm đang dùng card đồ họa rồi chạy lại |

<details>
<summary><b>Train lại hoặc sửa code</b> (chỉ để chạy thì không cần đọc, bấm để mở)</summary>

Các lệnh dưới gõ sau khi chạy `.\.venv\Scripts\activate`.

| Bước | Lệnh | Ra |
|---|---|---|
| Quay phiên (sáng, trưa, chiều, đêm, cuối tuần) | `python src/capture.py stream --cam songridan --minutes 15` | `data/raw/songridan/*.mkv` |
| Đặt vạch cho video không quay toàn màn hình | `python src/scene.py <video>` | `<video>.scene.json` |
| Baseline (model COCO, chưa train) | `python src/run.py <video> --show` | `runs/count/<tên>/` |
| Cắt clip đếm từ phiên **riêng** | `python src/cut_clips.py <phien.mkv> --len 300 --n 2` | `data/count_clips/` |
| Đếm tay clip | `python src/manual_count.py <clip>` | `<clip>.gt.csv` |
| Trích frame (bỏ phiên đếm) | `python src/extract_frames.py data\raw\songridan --every 1.5` | `data/frames/<phiên>/images` |
| Gán nhãn sơ bộ | `python src/autolabel.py` | `data/frames/<phiên>/labels` |
| Sửa nhãn | `python src/label_fix.py data\frames\<phiên>` | nhãn đã sửa |
| Tạo dataset, chia theo phiên | `python src/make_dataset.py --degrade 0.3` | `data/dataset/data.yaml` |
| Train | `python src/train.py --model yolo26s.pt --imgsz 960 --name s960` | `runs/train/s960/weights/best.pt` |
| mAP tập test | `python src/train.py --test runs\train\s960\weights\best.pt --name s960` | `runs/test/s960/metrics.json` |
| Chấm sai số đếm | `python src/evaluate_count.py data\count_clips --model runs\train\s960\weights\best.pt --name s960` | `runs/eval/s960/report.md` |
| Bảng tốc độ | `python src/benchmark.py runs\train\s960\weights\best.pt --video <clip>` | `runs/bench/bench.md` |

Các file chính:

- `src/common.py`: cấu hình cảnh (vùng video, vạch, vùng detect), đọc video, vẽ.
- `src/counter.py`: **luật đếm cắt vạch** (lõi). Test ở `tests/test_counter.py`.
- `src/run.py`: cắt vùng detect, chạy YOLO, ByteTrack, đếm, ghi video kết quả, `events.csv` và `summary.json`.
- `src/app.py`, `src/player.py`: giao diện đếm và phần phát lại (tua, đổi tốc độ, không ảnh hưởng số đếm).
- `configs/line_songridan.json`: vạch A-B, vùng detect, vùng trễ, tên chiều. `configs/bytetrack.yaml`, `configs/botsort.yaml`: tracker.

Video trong `samples/` trích từ camera EarthCam Songridan-gil, chỉ dùng để chạy thử cho mục đích học tập.

</details>
