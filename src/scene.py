"""Dat vach dem cho MOT video quay man hinh (vd video thay gui). Luu <video>.scene.json.

  python src/scene.py video.mkv              # mo cua so de chinh
  python src/scene.py video.mkv --at 60      # lay khung hinh o giay 60 de ve
  python src/scene.py video.mkv --full       # khong mo cua so: vung video = ca khung, vach mac dinh

Cac buoc trong cua so:
  1. Keo chuot chon VUNG VIDEO EarthCam (bo thanh trinh duyet, vien den), ENTER de nhan.
     Nhan ENTER ngay (khong keo) = ca khung hinh. Vach mac dinh tu dong co gian theo vung nay.
  2. Man hinh kiem tra:  ENTER/s = luu   v = chon lai vung video   l = ve lai vach (click A roi B)
                         r = chon lai vung detect   x = dao ten hai chieu   +/- = noi rong vung tre
                         n/p = khung hinh sau/truoc 5 giay   q/ESC = thoat khong luu
"""
import argparse
import copy

import cv2

from common import (build_scene, draw_scene, fit_for_display, load_scene_dict, open_video,
                    read_frame_at, save_scene_dict, video_duration)

WIN = "dat vach dem"


def select_rect(img, title):
    disp, s = fit_for_display(img)
    r = cv2.selectROI(title, disp, showCrosshair=False, fromCenter=False)
    cv2.destroyWindow(title)
    if r[2] < 10 or r[3] < 10:
        return None
    return [int(round(v / s)) for v in r]


def click_two_points(img, title):
    disp, s = fit_for_display(img)
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x / s, y / s))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, cb)
    while len(pts) < 2:
        v = disp.copy()
        cv2.putText(v, "Click diem A roi diem B (ESC huy)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        for k, p in enumerate(pts):
            cv2.circle(v, (int(p[0] * s), int(p[1] * s)), 5, (0, 0, 255), -1)
            cv2.putText(v, "AB"[k], (int(p[0] * s) + 6, int(p[1] * s) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(title, v)
        if (cv2.waitKey(20) & 0xFF) == 27:
            break
    cv2.destroyWindow(title)
    return pts if len(pts) == 2 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--cam", default="songridan")
    ap.add_argument("--at", type=float, default=5.0, help="giay lay khung hinh")
    ap.add_argument("--full", action="store_true", help="khong mo cua so, dung ca khung hinh")
    a = ap.parse_args()

    d = load_scene_dict(a.video, a.cam)
    cap, fps, n, W, H = open_video(a.video)
    cap.release()
    dur = video_duration(a.video)
    at = min(a.at, max(0.0, dur - 1))
    frame = read_frame_at(a.video, at)

    if a.full:
        d["video_region"] = None
        print("Da luu:", save_scene_dict(a.video, d))
        return

    print(f"Video {W}x{H}, {fps:.1f} fps, {dur:.0f}s. Dang dung: {d['_source']}")
    if d["video_region"] is None:
        d["video_region"] = select_rect(frame, "1. Keo chon VUNG VIDEO, ENTER (ENTER ngay = ca khung)")

    while True:
        sc = build_scene(d, W, H)
        vis = draw_scene(frame.copy(), sc)
        disp, s = fit_for_display(vis)
        help_ = "ENTER luu | v vung video | l ve vach | r vung detect | x dao chieu | +/- vung tre | n/p tua | q thoat"
        cv2.rectangle(disp, (0, disp.shape[0] - 26), (disp.shape[1], disp.shape[0]), (0, 0, 0), -1)
        cv2.putText(disp, help_, (6, disp.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow(WIN, disp)
        k = cv2.waitKey(0) & 0xFF
        x, y, w, h = sc.region
        if k in (13, 10, ord("s")):
            cv2.destroyAllWindows()
            print("Da luu:", save_scene_dict(a.video, d))
            print("Vung video:", sc.region, " Vach:", [round(v) for v in sc.A + sc.B], " Vung detect:", sc.roi)
            return
        if k in (ord("q"), 27):
            cv2.destroyAllWindows()
            print("Thoat, khong luu.")
            return
        if k == ord("v"):
            cv2.destroyWindow(WIN)
            d["video_region"] = select_rect(frame, "Keo chon VUNG VIDEO, ENTER (ENTER ngay = ca khung)")
        elif k == ord("l"):
            cv2.destroyWindow(WIN)
            pts = click_two_points(frame, "Ve vach")
            if pts:
                d["line"] = {"A": [round((pts[0][0] - x) / w, 4), round((pts[0][1] - y) / h, 4)],
                             "B": [round((pts[1][0] - x) / w, 4), round((pts[1][1] - y) / h, 4)]}
        elif k == ord("r"):
            cv2.destroyWindow(WIN)
            r = select_rect(frame, "Keo chon VUNG DETECT quanh vach, ENTER")
            if r:
                d["det_roi"] = [round((r[0] - x) / w, 4), round((r[1] - y) / h, 4),
                                round((r[0] + r[2] - x) / w, 4), round((r[1] + r[3] - y) / h, 4)]
        elif k == ord("x"):
            m = copy.deepcopy(d["sign_to_direction"])
            d["sign_to_direction"] = {"+-": m["-+"], "-+": m["+-"]}
        elif k in (ord("+"), ord("=")):
            d["band"] = round(d["band"] * 1.25, 4)
        elif k == ord("-"):
            d["band"] = round(max(0.002, d["band"] / 1.25), 4)
        elif k in (ord("n"), ord("p")):
            at = max(0.0, min(dur - 1, at + (5 if k == ord("n") else -5)))
            frame = read_frame_at(a.video, at)


if __name__ == "__main__":
    main()
