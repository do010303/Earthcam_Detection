"""Gan nhan so bo bang model lon (PLAN.md muc 4.3), roi sua tay bang label_fix.py.

  python src/autolabel.py data\\frames                     # moi phien chua co nhan
  python src/autolabel.py data\\frames --model yolo26x.pt --imgsz 1280 --overwrite

Ghi nhan YOLO (lop 0 = person) vao data/frames/<phien>/labels/*.txt.
Loai nguoi ngoi tren xe dap/xe may (giong luat dem). Box diem thap (conf < --sure) van duoc ghi
nhung anh do duoc dua len dau danh sach can xem: data/frames/<phien>/review.txt
"""
import argparse
from pathlib import Path

from common import ROOT
from run import rider_flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", nargs="*", default=[str(ROOT / "data" / "frames")])
    ap.add_argument("--model", default="yolo26x.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.3, help="nguong ghi box")
    ap.add_argument("--sure", type=float, default=0.55, help="duoi nguong nay coi la can xem lai")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    names = model.names
    pid = next(k for k, v in names.items() if v == "person")
    wid = [k for k, v in names.items() if v in ("bicycle", "motorcycle")]

    img_dirs = []
    for f in map(Path, a.frames):
        img_dirs += [f] if f.name == "images" else sorted(f.rglob("images"))
    for imgs in img_dirs:
        lab = imgs.parent / "labels"
        lab.mkdir(exist_ok=True)
        files = sorted(p for p in imgs.iterdir() if p.suffix.lower() in (".jpg", ".png"))
        if not a.overwrite:
            files = [p for p in files if not (lab / (p.stem + ".txt")).exists()]
        if not files:
            print(f"{imgs.parent.name}: da co nhan")
            continue
        review, nbox = [], 0
        for k in range(0, len(files), a.batch):
            chunk = files[k:k + a.batch]
            for p, r in zip(chunk, model.predict([str(x) for x in chunk], imgsz=a.imgsz, conf=a.conf,
                                                 classes=[pid] + wid, device=a.device, verbose=False)):
                b = r.boxes
                cls = b.cls.cpu().numpy().astype(int)
                xyxy = b.xyxy.cpu().numpy()
                conf = b.conf.cpu().numpy()
                xywhn = b.xywhn.cpu().numpy()
                P = [k2 for k2 in range(len(cls)) if cls[k2] == pid]
                flags = rider_flags([xyxy[k2] for k2 in P], [xyxy[k2] for k2 in range(len(cls)) if cls[k2] in wid])
                keep = [k2 for k2, f in zip(P, flags) if not f]
                lines = [f"0 {xywhn[k2][0]:.6f} {xywhn[k2][1]:.6f} {xywhn[k2][2]:.6f} {xywhn[k2][3]:.6f}" for k2 in keep]
                (lab / (p.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                nbox += len(lines)
                unsure = sum(conf[k2] < a.sure for k2 in keep) + sum(flags)
                if unsure:
                    review.append((int(unsure), p.name))
            print(f"\r{imgs.parent.name}: {min(k + a.batch, len(files))}/{len(files)}", end="", flush=True)
        review.sort(reverse=True)
        (imgs.parent / "review.txt").write_text("\n".join(n for _, n in review) + "\n", encoding="utf-8")
        print(f"\r{imgs.parent.name}: {len(files)} anh, {nbox} box, {len(review)} anh can xem ky")


if __name__ == "__main__":
    main()
