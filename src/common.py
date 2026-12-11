"""Phan dung chung: cau hinh canh (vung video, vach dem, vung detect), doc video, ve.

Mot "canh" (scene) mo ta cach dat vach dem len MOT video cu the:
  - video_region: [x, y, w, h] pixel, vung chua hinh EarthCam trong video quay man hinh
                  (null = ca khung hinh, dung khi quay toan man hinh).
  - line: A, B chuan hoa theo video_region (0..1).
  - det_roi: [x1, y1, x2, y2] chuan hoa theo video_region, vung cat ra de dua vao YOLO.
  - band: nua be rong vung tre quanh vach, chuan hoa theo chieu cao video_region.
  - sign_to_direction: "+-" / "-+" -> ten chieu.
  - end_margin: cho phep cat hoi lo ra ngoai hai dau A, B (ti le do dai vach).
Moi video co the co file rieng <video>.scene.json (tao bang src/scene.py);
neu khong co thi lay mac dinh tu configs/line_<cam>.json.
"""
import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
VIDEO_EXT = (".mkv", ".mp4", ".avi", ".mov", ".webm", ".ts")


# ---------------------------------------------------------------- canh / vach
@dataclass
class Scene:
    frame_w: int
    frame_h: int
    region: tuple          # x, y, w, h pixel
    A: tuple               # pixel trong khung hinh goc
    B: tuple
    roi: tuple             # x1, y1, x2, y2 pixel
    band_px: float
    sign_to_direction: dict
    source: str = ""
    end_margin: float = 0.02

    @property
    def directions(self):
        return [self.sign_to_direction["+-"], self.sign_to_direction["-+"]]


def default_scene_dict(cam="songridan"):
    cfg = json.loads((CONFIGS / f"line_{cam}.json").read_text(encoding="utf-8"))
    return {
        "cam": cam,
        "video_region": None,
        "line": cfg["line_norm"],
        "det_roi": cfg.get("det_roi_norm", [0.0, 0.0, 1.0, 1.0]),
        "band": cfg.get("band_norm", 0.012),
        "sign_to_direction": cfg.get("sign_to_direction", {"+-": "A_to_B", "-+": "B_to_A"}),
        "end_margin": cfg.get("end_margin", 0.02),
    }


def scene_path(video):
    video = Path(video)
    return video.with_name(video.name + ".scene.json")


def load_scene_dict(video=None, cam="songridan", scene_file=None):
    for p in (scene_file, scene_path(video) if video else None):
        if p and Path(p).exists():
            d = default_scene_dict(cam)
            d.update(json.loads(Path(p).read_text(encoding="utf-8")))
            d["_source"] = str(p)
            return d
    d = default_scene_dict(cam)
    d["_source"] = f"configs/line_{cam}.json (mac dinh, ca khung hinh)"
    return d


def build_scene(d, frame_w, frame_h):
    x, y, w, h = d["video_region"] or (0, 0, frame_w, frame_h)
    to_px = lambda p: (x + p[0] * w, y + p[1] * h)
    r = d["det_roi"]
    roi = (int(round(x + r[0] * w)), int(round(y + r[1] * h)),
           int(round(x + r[2] * w)), int(round(y + r[3] * h)))
    roi = (max(0, roi[0]), max(0, roi[1]), min(frame_w, roi[2]), min(frame_h, roi[3]))
    return Scene(frame_w, frame_h, (x, y, w, h), to_px(d["line"]["A"]), to_px(d["line"]["B"]),
                 roi, d["band"] * h, d["sign_to_direction"], d.get("_source", ""), d.get("end_margin", 0.02))


def load_scene(video, frame_w, frame_h, cam="songridan", scene_file=None):
    return build_scene(load_scene_dict(video, cam, scene_file), frame_w, frame_h)


def save_scene_dict(video, d):
    d = {k: v for k, v in d.items() if not k.startswith("_")}
    p = scene_path(video)
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


# ---------------------------------------------------------------- video
def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Khong mo duoc video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0 or fps > 240:
        fps = 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, fps, n, w, h


def read_frame_at(path, sec=0.0):
    cap, fps, n, w, h = open_video(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Khong doc duoc frame tu {path}")
    return frame


def video_duration(path):
    """Do dai that (giay) theo ffprobe; video quay man hinh hay co frame rate thay doi (VFR)
    nen so frame / fps trong metadata co the sai nhieu."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        cap, fps, n, _, _ = open_video(path)
        cap.release()
        return n / fps if n else 0.0


def iter_frames(cap, fps, start=0.0, end=None, stride=1):
    """Tra ve (so thu tu frame, thoi diem THAT theo timestamp cua video (giay), frame).
    Dung timestamp thay vi chi_so/fps vi video VFR (Xbox Game Bar, OBS, luong EarthCam) lech toi 25%."""
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    i = int(round(start * fps))
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if end is not None and t >= end:
            break
        if k % stride == 0:
            yield i, t, frame
        i += 1
        k += 1


def list_videos(paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in VIDEO_EXT)
        elif p.exists():
            out.append(p)
        else:
            raise SystemExit(f"Khong thay: {p}")
    return out


# ---------------------------------------------------------------- hien thi
def fit_for_display(img, max_w=1600, max_h=900):
    """Thu nho de vua man hinh laptop; tra ve anh va he so (toa do goc = toa do hien thi / s)."""
    h, w = img.shape[:2]
    s = min(1.0, max_w / w, max_h / h)
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img, s


def draw_scene(img, sc, counts=None, flash=False):
    x, y, w, h = map(int, sc.region)
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (120, 120, 120), 1)
    cv2.rectangle(img, sc.roi[:2], sc.roi[2:], (255, 200, 0), 1)
    A = np.array(sc.A, float)
    B = np.array(sc.B, float)
    n = np.array([-(B - A)[1], (B - A)[0]])
    n = n / (np.linalg.norm(n) + 1e-9) * sc.band_px
    for off in (n, -n):
        cv2.line(img, tuple((A + off).astype(int)), tuple((B + off).astype(int)), (0, 0, 160), 1)
    cv2.line(img, tuple(A.astype(int)), tuple(B.astype(int)), (0, 255, 255) if flash else (0, 0, 255), 2)
    cv2.putText(img, "A", tuple(A.astype(int) + [-18, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(img, "B", tuple(B.astype(int) + [6, 18]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    # mui ten chieu "+-": tu phia duong sang phia am
    mid = (A + B) / 2
    unit = n / (np.linalg.norm(n) + 1e-9)
    side_pos = mid + unit * 30 if side_of(mid + unit * 30, sc.A, sc.B) > 0 else mid - unit * 30
    side_neg = 2 * mid - side_pos
    cv2.arrowedLine(img, tuple(side_pos.astype(int)), tuple(side_neg.astype(int)), (0, 220, 0), 2, tipLength=0.3)
    cv2.putText(img, sc.sign_to_direction["+-"], tuple(side_neg.astype(int) + [4, -4]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
    if counts is not None:
        lines = [f"{k}: {v}" for k, v in counts.items()]
        lines.append(f"tong: {sum(counts.values())}")
        cv2.rectangle(img, (8, 8), (300, 14 + 26 * len(lines)), (0, 0, 0), -1)
        for i, t in enumerate(lines):
            cv2.putText(img, t, (16, 32 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def side_of(P, A, B):
    return (B[0] - A[0]) * (P[1] - A[1]) - (B[1] - A[1]) * (P[0] - A[0])


# ---------------------------------------------------------------- csv
def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def session_name(path):
    """songridan_20261212_101500_screen_sang_xxx.mkv -> ten phien (bo duoi _p01)."""
    stem = Path(path).stem
    if len(stem) > 4 and stem[-4:-2] == "_p" and stem[-2:].isdigit():
        stem = stem[:-4]
    return stem


def day_part_of(name):
    for k in ("sang", "trua", "chieu", "dem"):
        if f"_{k}" in name:
            return k
    return "khac"
