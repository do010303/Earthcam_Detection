"""Dem tay tren clip de lam ground truth. Ve san vach va vung tre giong het luc may dem.

  python src/manual_count.py data\\count_clips\\clip01.mkv
  python src/manual_count.py clip01.mkv --who ban2       # nguoi dem thu hai, luu file rieng

Phim:  1 = mot nguoi cat vach theo chieu "+-" (mui ten xanh)   2 = chieu nguoc lai
       z = xoa lan bam cuoi     SPACE = dung/chay    . = tien 1 frame khi dung   , = lui 1 giay
       [ ] = cham/nhanh (0.25x..4x)    q = luu va thoat
Luat: bam khi CHAN nguoi vuot qua ca vung tre (hai vach do mo). Nguoi ngoi tren xe khong tinh.
Nguoi qua roi quay lai khi van con trong khung hinh: chi tinh 1, theo lan qua dau tien.
Ket qua: <clip>.gt.csv (hoac <clip>.gt_<who>.csv) gom thoi diem tung lan bam.
"""
import argparse
import time
from pathlib import Path

import cv2

from common import draw_scene, fit_for_display, load_scene, open_video, read_csv, write_csv


def gt_path(video, who=""):
    v = Path(video)
    return v.with_name(v.name + (f".gt_{who}.csv" if who else ".gt.csv"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--who", default="")
    ap.add_argument("--cam", default="songridan")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    a = ap.parse_args()

    cap, fps, n, W, H = open_video(a.video)
    sc = load_scene(a.video, W, H, a.cam)
    d_pos, d_neg = sc.sign_to_direction["+-"], sc.sign_to_direction["-+"]
    out = gt_path(a.video, a.who)
    events = []
    if out.exists():
        events = [{"frame": int(r["frame"]), "time_s": float(r["time_s"]), "direction": r["direction"]}
                  for r in read_csv(out)]
        print(f"Doc tiep {len(events)} lan dem tu {out.name}")
    i = int(a.start * fps)
    if a.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000.0)
    speed, paused = 1.0, False
    ok, frame = cap.read()
    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0     # timestamp that (video VFR)
    win = "dem tay: 1/2 dem, z xoa, space dung, [ ] toc do, q luu"
    while ok and (a.end is None or t < a.end):
        t0 = time.perf_counter()
        counts = {d_pos: sum(e["direction"] == d_pos for e in events),
                  d_neg: sum(e["direction"] == d_neg for e in events)}
        vis = draw_scene(frame.copy(), sc, counts)
        cv2.putText(vis, f"t={t:7.1f}s  x{speed:g}{'  DUNG' if paused else ''}", (W - 330, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        disp, _ = fit_for_display(vis)
        cv2.imshow(win, disp)
        wait = 0 if paused else max(1, int(1000 / (fps * speed) - (time.perf_counter() - t0) * 1000))
        k = cv2.waitKey(wait) & 0xFF
        if k == ord("q"):
            break
        if k in (ord("1"), ord("2")):
            events.append({"frame": i, "time_s": round(t, 2), "direction": d_pos if k == ord("1") else d_neg})
            print(f"  {t:7.1f}s  {events[-1]['direction']}")
            continue
        if k == ord("z") and events:
            print("  xoa:", events.pop())
            continue
        if k == ord(" "):
            paused = not paused
            continue
        if k == ord("["):
            speed = max(0.25, speed / 2)
            continue
        if k == ord("]"):
            speed = min(4.0, speed * 2)
            continue
        if k == ord(","):
            i = max(0, i - int(fps))
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - 1.0) * 1000.0)
            ok, frame = cap.read()
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            continue
        if paused and k != ord("."):
            continue
        ok, frame = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        i += 1
    cap.release()
    cv2.destroyAllWindows()
    events.sort(key=lambda e: e["time_s"])
    write_csv(out, events, ["frame", "time_s", "direction"])
    tot = {d: sum(e["direction"] == d for e in events) for d in (d_pos, d_neg)}
    print(f"Da luu {out}: {tot}, dem den t={t:.1f}s")


if __name__ == "__main__":
    main()
