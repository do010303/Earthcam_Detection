"""Sua nhan YOLO mot lop (person) ngay tren may, khong can CVAT/Roboflow.

  python src/label_fix.py data\\frames\\<phien>              # xem anh can xem ky truoc (review.txt)
  python src/label_fix.py data\\frames\\<phien> --all        # tat ca anh, theo thu tu

Chuot: keo chuot trai = ve box moi     click phai vao box = xoa box
Phim:  d / SPACE = anh sau (tu luu)    a = anh truoc     z = hoan tac
       c = xoa het box trong anh       h = an/hien box   q = luu va thoat
Anh da xem duoc ghi vao done.txt; lan sau mo lai se bo qua (tru khi --all).
Quy uoc (PLAN.md 4.3): chi nguoi di bo; ve ca nguoi bi che mot phan; khong ve nguoi ngoi tren xe.
"""
import argparse
from pathlib import Path

import cv2

from common import fit_for_display

WIN = "sua nhan: keo=ve, chuot phai=xoa, d/space=sau, a=truoc, z=hoan tac, q=thoat"


def load(lab):
    if not lab.exists():
        return []
    out = []
    for ln in lab.read_text(encoding="utf-8").split("\n"):
        p = ln.split()
        if len(p) == 5:
            out.append([float(v) for v in p[1:]])
    return out


def save(lab, boxes):
    lab.write_text("".join(f"0 {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n" for b in boxes), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--zoom", type=float, default=2.0, help="phong to anh (nguoi nho)")
    a = ap.parse_args()
    ses = Path(a.session)
    imgs, labs = ses / "images", ses / "labels"
    labs.mkdir(exist_ok=True)
    files = sorted(p.name for p in imgs.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    done_f = ses / "done.txt"
    done = set(done_f.read_text(encoding="utf-8").split()) if done_f.exists() else set()
    rv = ses / "review.txt"
    if rv.exists() and not a.all:
        first = [n for n in rv.read_text(encoding="utf-8").split() if n in files]
        files = first + [n for n in files if n not in set(first)]
    if not a.all:
        files = [n for n in files if n not in done]
    if not files:
        print("Da xem het. Dung --all de xem lai.")
        return
    print(f"{len(files)} anh can xem ({len(done)} da xong)")

    st = {"boxes": [], "drag": None, "cur": None, "undo": [], "hide": False}
    idx = 0

    def cb(ev, x, y, flags, param):
        s, W, H = param["s"], param["W"], param["H"]
        X, Y = x / s, y / s
        if ev == cv2.EVENT_LBUTTONDOWN:
            st["drag"], st["cur"] = (X, Y), (X, Y)
        elif ev == cv2.EVENT_MOUSEMOVE and st["drag"]:
            st["cur"] = (X, Y)
        elif ev == cv2.EVENT_LBUTTONUP and st["drag"]:
            (x0, y0), (x1, y1) = st["drag"], (X, Y)
            st["drag"] = None
            if abs(x1 - x0) > 3 and abs(y1 - y0) > 3:
                st["undo"].append([b[:] for b in st["boxes"]])
                st["boxes"].append([(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, abs(x1 - x0) / W, abs(y1 - y0) / H])
        elif ev == cv2.EVENT_RBUTTONDOWN:
            hit = [k for k, b in enumerate(st["boxes"])
                   if abs(X / W - b[0]) <= b[2] / 2 and abs(Y / H - b[1]) <= b[3] / 2]
            if hit:
                k = min(hit, key=lambda k: st["boxes"][k][2] * st["boxes"][k][3])
                st["undo"].append([b[:] for b in st["boxes"]])
                st["boxes"].pop(k)

    cv2.namedWindow(WIN)
    param = {}
    cv2.setMouseCallback(WIN, cb, param)
    while 0 <= idx < len(files):
        name = files[idx]
        img = cv2.imread(str(imgs / name))
        H, W = img.shape[:2]
        big = cv2.resize(img, None, fx=a.zoom, fy=a.zoom, interpolation=cv2.INTER_CUBIC)
        _, s = fit_for_display(big)
        param.update(s=s * a.zoom, W=W, H=H)
        lab = labs / (Path(name).stem + ".txt")
        st["boxes"], st["undo"] = load(lab), []
        while True:
            disp, _ = fit_for_display(big)
            ss = param["s"]
            if not st["hide"]:
                for b in st["boxes"]:
                    p1 = (int((b[0] - b[2] / 2) * W * ss), int((b[1] - b[3] / 2) * H * ss))
                    p2 = (int((b[0] + b[2] / 2) * W * ss), int((b[1] + b[3] / 2) * H * ss))
                    cv2.rectangle(disp, p1, p2, (0, 255, 0), 1)
            if st["drag"] and st["cur"]:
                cv2.rectangle(disp, tuple(int(v * ss) for v in st["drag"]), tuple(int(v * ss) for v in st["cur"]), (0, 255, 255), 1)
            cv2.putText(disp, f"{idx + 1}/{len(files)} {name}  box={len(st['boxes'])}", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            cv2.imshow(WIN, disp)
            k = cv2.waitKey(20) & 0xFF
            if k in (ord("d"), ord(" "), ord("a"), ord("q")):
                save(lab, st["boxes"])
                done.add(name)
                done_f.write_text("\n".join(sorted(done)) + "\n", encoding="utf-8")
                idx = idx + 1 if k in (ord("d"), ord(" ")) else (idx - 1 if k == ord("a") else -99)
                break
            if k == ord("z") and st["undo"]:
                st["boxes"] = st["undo"].pop()
            elif k == ord("c"):
                st["undo"].append([b[:] for b in st["boxes"]])
                st["boxes"] = []
            elif k == ord("h"):
                st["hide"] = not st["hide"]
        if idx == -1:
            idx = 0
    cv2.destroyAllWindows()
    print(f"Da xem {len(done)} anh. Nhan o {labs}")


if __name__ == "__main__":
    main()
