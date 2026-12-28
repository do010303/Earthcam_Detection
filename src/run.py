"""Pipeline dem: cat vung detect -> YOLO -> ByteTrack -> luat cat vach. Chay tren file video.

  python src/run.py data\\count_clips\\clip01.mkv                     # model mac dinh (COCO)
  python src/run.py clip.mkv --model runs\\train\\s960\\weights\\best.pt --show
  python src/run.py clip.mkv --start 30 --end 330                     # chi dem doan 30s -> 5m30s
  python src/run.py data\\count_clips --tracker configs\\botsort.yaml  # ca thu muc

Ket qua: runs/count/<ten>/ gom <ten>_out.mp4 (video co ve), events.csv, summary.json.
Truoc khi chay video cua thay, dat vach bang: python src/scene.py <video>
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from common import (ROOT, draw_scene, fit_for_display, iter_frames, list_videos, load_scene,
                    open_video, video_duration, write_csv)
from counter import LineCounter

DEFAULT_MODEL = "yolo26s.pt"
TWO_WHEELERS = ("bicycle", "motorcycle")


def rider_flags(person_boxes, wheel_boxes):
    """Nguoi ngoi tren xe: box nguoi chong len box xe dap/xe may, xe nam o nua duoi nguoi."""
    flags = []
    for p in person_boxes:
        pa = max(1.0, (p[2] - p[0]) * (p[3] - p[1]))
        r = False
        for w in wheel_boxes:
            ix = max(0.0, min(p[2], w[2]) - max(p[0], w[0]))
            iy = max(0.0, min(p[3], w[3]) - max(p[1], w[1]))
            if ix * iy / pa > 0.2 and (w[1] + w[3]) / 2 > (p[1] + p[3]) / 2:
                r = True
                break
        flags.append(r)
    return flags


def result_items(dets, counter):
    """[(id, box, mau)] cua mot frame: xanh = da dem, cam = chua dem, xam = nguoi tren xe."""
    items = []
    for (rid, box, rider) in dets:
        st = counter.state_of(rid)
        color = (160, 160, 160) if rider else ((0, 200, 0) if st and st.counted else (0, 165, 255))
        items.append((st.tid if st else rid, [int(v) for v in box], color,
                      (int((box[0] + box[2]) / 2), int(box[3]))))
    return items


def draw_result(vis, sc, items, trails, counts, flash, t_sec):
    """Ve box, ID, vet di (trails: id -> cac diem chan gan nhat), vach va so dem len frame."""
    for (tid, bx, color, _) in items:
        cv2.rectangle(vis, tuple(bx[:2]), tuple(bx[2:]), color, 2)
        cv2.putText(vis, str(tid), (bx[0], bx[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        tr = trails.get(tid, ())
        if len(tr) > 1:
            cv2.polylines(vis, [np.array(tr, np.int32)], False, color, 1)
    draw_scene(vis, sc, counts, flash=flash)
    cv2.putText(vis, f"t={t_sec:7.1f}s", (vis.shape[1] - 170, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


def count_video(video, model="yolo26s.pt", tracker="configs/bytetrack.yaml", imgsz=960, conf=0.1,
                device=None, half=False, start=0.0, end=None, stride=1, cam="songridan",
                scene_file=None, out_dir=None, save_video=True, show=False, min_age=5,
                relink=True, on_frame=None, quiet=False, coast=True, on_result=None):
    """on_result(t, items, counts, flash) goi sau moi frame (app.py dung de phat lai); tra ve False = dung."""
    from ultralytics import YOLO

    video = Path(video)
    cap, fps, n_total, W, H = open_video(video)
    sc = load_scene(video, W, H, cam, scene_file)
    yolo = YOLO(str(model))
    names = yolo.names
    pid = next((k for k, v in names.items() if v == "person"), 0)
    wheel_ids = [k for k, v in names.items() if v in TWO_WHEELERS]
    classes = [pid] + wheel_ids
    tracker = str(ROOT / tracker) if not Path(tracker).is_absolute() and (ROOT / tracker).exists() else str(tracker)

    counter = LineCounter(sc.A, sc.B, sc.band_px, sc.sign_to_direction, min_age=min_age,
                          end_margin=sc.end_margin, relink=relink, **({} if coast else {"coast_frames": 0}))
    out_dir = Path(out_dir or ROOT / "runs" / "count" / video.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    if save_video:
        writer = cv2.VideoWriter(str(out_dir / f"{video.stem}_out.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (W, H))
    x1, y1, x2, y2 = sc.roi
    trails = {}
    flash_until = -1
    t0 = time.perf_counter()
    t_last = t0
    n_done = 0
    infer_ms = deque(maxlen=200)
    end_s = end if end else (video_duration(video) or None)
    stopped = False

    for i, t_sec, frame in iter_frames(cap, fps, start, end, stride):
        crop = np.ascontiguousarray(frame[y1:y2, x1:x2])
        ti = time.perf_counter()
        res = yolo.track(crop, persist=True, tracker=tracker, imgsz=imgsz, conf=conf, classes=classes,
                         device=device, quantize=16 if half else None, verbose=False)[0]
        infer_ms.append((time.perf_counter() - ti) * 1000)
        dets, persons = [], []
        b = res.boxes
        if b is not None and len(b) and b.id is not None:
            xyxy = b.xyxy.cpu().numpy() + [x1, y1, x1, y1]
            cls = b.cls.cpu().numpy().astype(int)
            ids = b.id.cpu().numpy().astype(int)
            confs = b.conf.cpu().numpy()
            persons = [(ids[k], xyxy[k], confs[k]) for k in range(len(ids)) if cls[k] == pid]
            wheels = [xyxy[k] for k in range(len(ids)) if cls[k] in wheel_ids]
            flags = rider_flags([p[1] for p in persons], wheels)
            dets = [(int(p[0]), tuple(map(float, p[1])), f) for p, f in zip(persons, flags)]
        new = counter.update(i, t_sec, dets)
        if new:
            flash_until = i + int(fps / 3)
        n_done += 1

        items = result_items(dets, counter)
        if on_result and on_result(t_sec, items, dict(counter.counts), i <= flash_until) is False:
            stopped = True
            break
        vis = None
        if writer is not None or show or on_frame:
            vis = frame.copy()
            for (tid, _, _, foot) in items:
                trails.setdefault(tid, deque(maxlen=30)).append(foot)
            draw_result(vis, sc, items, trails, counter.counts, i <= flash_until, t_sec)
            if writer is not None:
                writer.write(vis)
            if on_frame:
                if on_frame(vis, counter, t_sec) is False:
                    stopped = True
                    break
            if show:
                disp, _ = fit_for_display(vis)
                cv2.imshow("dem nguoi (q: dung, space: tam dung)", disp)
                k = cv2.waitKey(1) & 0xFF
                if k == ord(" "):
                    k = cv2.waitKey(0) & 0xFF
                if k == ord("q"):
                    stopped = True
                    break
        now = time.perf_counter()
        if not quiet and now - t_last > 2:
            t_last = now
            pct = f"{100 * (t_sec - start) / (end_s - start):5.1f}%" if end_s else ""
            print(f"\r{video.name}: {pct} t={t_sec:7.1f}s  {n_done / (now - t0):5.1f} fps  "
                  f"{counter.counts}", end="", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t0
    summary = {
        "video": str(video), "model": str(model), "tracker": Path(tracker).name, "imgsz": imgsz,
        "conf": conf, "half": half, "stride": stride, "start_s": start, "end_s": end,
        "video_fps": round(fps, 2), "frame_size": [W, H], "frames_processed": n_done,
        "proc_fps": round(n_done / elapsed, 1) if elapsed else 0,
        "infer_ms_mean": round(float(np.mean(infer_ms)), 1) if infer_ms else None,
        "counts": counter.counts, "total": sum(counter.counts.values()),
        "relinks": counter.n_relink, "coasts": counter.n_coast, "foot_fixes": counter.n_trunc, "stopped_early": stopped, "scene": sc.source,
        "line_px": [list(map(round, sc.A)), list(map(round, sc.B))], "roi_px": list(sc.roi),
    }
    write_csv(out_dir / "events.csv", counter.events,
              ["frame", "time_s", "track_id", "raw_id", "direction", "x", "y", "t_on_line"])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if not quiet:
        print(f"\r{video.name}: {counter.counts} tong={summary['total']}  "
              f"({summary['proc_fps']} fps) -> {out_dir}")
    return summary


def add_common_args(ap):
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tracker", default="configs/bytetrack.yaml")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.1, help="nguong detect dua vao tracker (de thap cho ByteTrack)")
    ap.add_argument("--device", default=None, help="0 = GPU dau tien, cpu")
    ap.add_argument("--half", action="store_true", help="FP16")
    ap.add_argument("--stride", type=int, default=1, help="xu ly moi frame thu k")
    ap.add_argument("--cam", default="songridan")
    ap.add_argument("--min-age", type=int, default=5)
    ap.add_argument("--no-relink", action="store_true")
    ap.add_argument("--no-coast", action="store_true", help="tat ngoai suy khi mat dau sat vach")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="file video hoac thu muc")
    add_common_args(ap)
    ap.add_argument("--start", type=float, default=0.0, help="giay bat dau dem")
    ap.add_argument("--end", type=float, default=None, help="giay ket thuc dem")
    ap.add_argument("--scene", default=None, help="file scene.json (mac dinh: <video>.scene.json)")
    ap.add_argument("--out", default=None, help="thu muc ket qua (mac dinh runs/count/<ten video>)")
    ap.add_argument("--tag", default="", help="hau to thu muc ket qua, vd: _bytetrack_s960")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    for v in list_videos(a.videos):
        out = Path(a.out) / (v.stem + a.tag) if a.out else ROOT / "runs" / "count" / (v.stem + a.tag)
        count_video(v, a.model, a.tracker, a.imgsz, a.conf, a.device, a.half, a.start, a.end, a.stride,
                    a.cam, a.scene, out, not a.no_video, a.show, a.min_age, not a.no_relink,
                    coast=not a.no_coast)


if __name__ == "__main__":
    main()
