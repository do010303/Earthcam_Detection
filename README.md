# Earthcam Detection

**Chỉ cần chạy chương trình: xem [HUONG_DAN_CHAY.md](HUONG_DAN_CHAY.md).**

Project môn Trí tuệ nhân tạo và ứng dụng: đếm số người đi bộ đi qua vạch qua đường trên camera EarthCam Songridan-gil (Seoul), có phân biệt chiều. Đầu vào là **video quay màn hình**. Kế hoạch đầy đủ ở [PLAN.md](PLAN.md).

Máy chạy chính là **Windows**. Tất cả lệnh dưới đây gõ trong PowerShell, tại thư mục project, sau khi đã chạy `.\.venv\Scripts\activate`.

## 1. Cài đặt (một lần)

Chuyển từ máy Linux bằng file zip: xem [WINDOWS_GUIDE.md](WINDOWS_GUIDE.md).

1. Cập nhật driver NVIDIA. Cài Python 3.11 từ python.org (tick "Add to PATH") và Git for Windows.
2. Copy thư mục `data/` từ máy cũ sang (thư mục này không có trên git).
3. Chạy:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
   ```
   Script cài ffmpeg, tạo `.venv`, cài PyTorch CUDA và thư viện, chạy test luật đếm, rồi chạy thử 20 giây trên GPU. Phải thấy dòng `CUDA True` và 14 dòng `OK`.

Trước khi quay: cắm sạc, tắt chế độ ngủ, bật Do Not Disturb, tạm dừng Windows Update, Display scale 100%, Chrome toàn màn hình 1920x1080. Nếu video quay ra bị đen, tắt "Hardware acceleration" trong Chrome.

## 2. Quy trình

| Bước | Lệnh | Ra |
|---|---|---|
| Quay phiên (sáng, trưa, chiều, đêm, cuối tuần) | `python src/capture.py screen --cam songridan --minutes 15 --delay 10` | `data/raw/songridan/*.mkv` |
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
| Demo lúc bảo vệ | `python src/app.py` | giao diện |

## 3. Các file

- `src/common.py`: cấu hình cảnh (vùng video, vạch, vùng detect), đọc video, vẽ.
- `src/counter.py`: **luật đếm cắt vạch** (lõi). Test ở `tests/test_counter.py`.
- `src/run.py`: cắt vùng detect, chạy YOLO, ByteTrack, đếm, ghi video kết quả, `events.csv` và `summary.json`.
- `src/app.py`, `src/player.py`: giao diện đếm và phần phát lại (tua, đổi tốc độ, không ảnh hưởng số đếm).
- `configs/line_songridan.json`: vạch A-B, vùng detect, vùng trễ, tên chiều. `configs/bytetrack.yaml`, `configs/botsort.yaml`: tracker.

## 4. Lúc bảo vệ

1. Mở `python src/app.py`, chọn video, chọn weight, bấm **ĐẾM**. Video lấy thẳng từ camera dùng vạch có sẵn, không cần đặt vạch.
2. Chỉ khi video là quay màn hình có dính thanh trình duyệt: **Cài đặt thêm** → **Đặt vạch**, khoanh toàn bộ khung hình camera, ENTER, kiểm tra vạch rồi ENTER.
3. Tua lùi, đổi tốc độ 1x 2x 4x ngay trong cửa sổ để đối chiếu; `events.csv` ghi thời điểm từng lượt.

Video chỉ dùng cho mục đích học tập, không phát tán lại.
