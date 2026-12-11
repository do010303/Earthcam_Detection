"""Trich frame tu cac phien quay de gan nhan. Cat DUNG vung detect nhu luc chay run.py,
de anh train giong anh model thay khi dem.

  python src/extract_frames.py data\\raw\\songridan --every 1.5
  python src/extract_frames.py data\\raw\\songridan\\phien.mkv --every 1 --full   # ca vung video

Ra: data/frames/<phien>/images/<phien>_f<frame>.jpg
Bo qua: phien trong data/count_clips/sessions.txt, va frame gan nhu y het frame truoc
(canh vang, khong ai di chuyen) theo nguong --min-diff.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from common import ROOT, iter_frames, list_videos, load_scene, open_video, session_name

OUT = ROOT / "data" / "frames"


def held_out_sessions():
    p = ROOT / "data" / "count_clips" / "sessions.txt"
    return set(p.read_text(encoding="utf-8").split()) if p.exists() else set()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--every", type=float, default=1.5, help="giay giua hai frame")
    ap.add_argument("--min-diff", type=float, default=2.0, help="do khac trung binh toi thieu (0-255)")
    ap.add_argument("--full", action="store_true", help="lay ca vung video thay vi vung detect")
    ap.add_argument("--cam", default="songridan")
    ap.add_argument("--max", type=int, default=0, help="toi da so frame moi phien (0 = khong gioi han)")
    a = ap.parse_args()
    held = held_out_sessions()
    total = 0
    for v in list_videos(a.videos):
        ses = session_name(v)
        if ses in held:
            print(f"Bo qua {v.name}: phien danh cho dem")
            continue
        cap, fps, n, W, H = open_video(v)
        sc = load_scene(v, W, H, a.cam)
        if a.full:
            x, y, w, h = map(int, sc.region)
            box = (x, y, x + w, y + h)
        else:
            box = sc.roi
        d = OUT / ses / "images"
        d.mkdir(parents=True, exist_ok=True)
        step = max(1, int(round(a.every * fps)))
        prev, k = None, 0
        for i, t, frame in iter_frames(cap, fps, stride=step):
            crop = frame[box[1]:box[3], box[0]:box[2]]
            small = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
            if prev is not None and np.abs(small - prev).mean() < a.min_diff:
                continue
            prev = small
            cv2.imwrite(str(d / f"{v.stem}_f{i:06d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            k += 1
            if a.max and k >= a.max:
                break
        cap.release()
        total += k
        print(f"{v.name}: {k} anh ({box[2] - box[0]}x{box[3] - box[1]}) -> {d}")
    print(f"Tong {total} anh")


if __name__ == "__main__":
    main()
