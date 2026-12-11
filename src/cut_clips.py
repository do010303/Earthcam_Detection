"""Cat bo clip dem (3-5 phut) tu cac phien quay danh rieng de cham diem.

  python src/cut_clips.py data\\raw\\songridan\\songridan_20261214_201500_screen_dem.mkv --len 300 --n 2
  python src/cut_clips.py phien.mkv --at 60,480           # cat tai giay 60 va 480

Cac phien da dung de cat clip dem duoc ghi vao data/count_clips/sessions.txt va
make_dataset.py se KHONG dua chung vao train/val/test (tranh ro ri du lieu).
Clip duoc ma hoa lai (khong -c copy) de cat dung giay, va mang theo file scene neu co.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from common import ROOT, scene_path, session_name, video_duration

OUT = ROOT / "data" / "count_clips"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--len", type=float, default=300, help="do dai clip, giay")
    ap.add_argument("--n", type=int, default=2, help="so clip moi phien (chia deu)")
    ap.add_argument("--at", default=None, help="danh sach giay bat dau, vd 60,480")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    reg = OUT / "sessions.txt"
    known = set(reg.read_text(encoding="utf-8").split()) if reg.exists() else set()
    for v in map(Path, a.videos):
        dur = video_duration(v)
        if a.at:
            starts = [float(s) for s in a.at.split(",")]
        else:
            gap = (dur - a.n * a.len) / (a.n + 1)
            if gap < 0:
                raise SystemExit(f"{v.name} chi dai {dur:.0f}s, khong du {a.n} clip x {a.len:.0f}s")
            starts = [gap + k * (a.len + gap) for k in range(a.n)]
        for k, s in enumerate(starts, 1):
            out = OUT / f"{v.stem}_c{k:02d}.mkv"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{s:.2f}",
                            "-i", str(v), "-t", f"{a.len:.2f}", "-an", "-c:v", "libx264", "-preset",
                            "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(out)], check=True)
            if scene_path(v).exists():
                shutil.copy(scene_path(v), scene_path(out))
            print(f"{out.name}: tu {s:.0f}s, {a.len:.0f}s")
        known.add(session_name(v))
    reg.write_text("\n".join(sorted(known)) + "\n", encoding="utf-8")
    print(f"Phien danh cho dem (loai khoi dataset): {len(known)} -> {reg}")


if __name__ == "__main__":
    main()
