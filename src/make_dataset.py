"""Gop data/frames/<phien>/{images,labels} thanh data/dataset (dinh dang YOLO) va chia tap THEO PHIEN.

  python src/make_dataset.py                                   # tu chia ~70/15/15 theo phien, giu can bang buoi
  python src/make_dataset.py --val phienA --test phienB,phienC   # chi dinh tay
  python src/make_dataset.py --degrade 0.3                     # them 30% anh train bi lam xau

--degrade: tao them ban sao anh train da thu nho roi phong to lai, nen JPEG manh, lam mo nhe
-> gia lap video thay quay man hinh o do phan giai/chat luong thap hon (PLAN.md 2.3, 4.4).
Chi lay anh co file nhan (da autolabel/sua). Phien trong data/count_clips/sessions.txt bi loai.
Windows: dung hard link (khong can quyen admin), khong duoc thi copy.
"""
import argparse
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

from common import ROOT, day_part_of
from extract_frames import held_out_sessions

FRAMES = ROOT / "data" / "frames"
DS = ROOT / "data" / "dataset"


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def auto_split(sessions, sizes, seed, frac=0.15):
    """Chon tham lam phien cho test roi val (~frac so anh moi tap), luan phien giua cac buoi
    de test/val co ca ngay lan dem. Moi buoi luon giu lai it nhat 1 phien cho train."""
    rnd = random.Random(seed)
    by_part = defaultdict(list)
    for s in sessions:
        by_part[day_part_of(s)].append(s)
    for ss in by_part.values():
        rnd.shuffle(ss)
    split = {s: "train" for s in sessions}
    total = sum(sizes.values())
    for sub in ("test", "val"):
        got = 0
        parts = sorted(by_part, key=lambda k: -len(by_part[k]))
        while got < frac * total:
            cand = [k for k in parts if sum(split[s] == "train" for s in by_part[k]) >= 2]
            if not cand:
                break
            for k in cand:
                s = next(x for x in by_part[k] if split[x] == "train")
                split[s] = sub
                got += sizes[s]
                if got >= frac * total:
                    break
    return split


def degrade(img, rnd):
    h, w = img.shape[:2]
    f = rnd.uniform(0.4, 0.8)
    small = cv2.resize(img, (max(16, int(w * f)), max(16, int(h * f))), interpolation=cv2.INTER_AREA)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rnd.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rnd.randint(25, 60)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", default="", help="cac phien val, cach nhau dau phay")
    ap.add_argument("--test", default="", help="cac phien test")
    ap.add_argument("--degrade", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--empty-ratio", type=float, default=0.15, help="ti le toi da anh khong co nguoi trong train")
    a = ap.parse_args()

    held = held_out_sessions()
    data = {}
    for ses in sorted(p for p in FRAMES.iterdir() if (p / "labels").is_dir()):
        if ses.name in held:
            print(f"Loai {ses.name}: phien danh cho dem")
            continue
        pairs = [(img, ses / "labels" / (img.stem + ".txt")) for img in sorted((ses / "images").iterdir())]
        pairs = [(i, l) for i, l in pairs if l.exists()]
        if pairs:
            data[ses.name] = pairs
    if not data:
        raise SystemExit("Chua co phien nao co nhan trong data/frames")

    sizes = {s: len(v) for s, v in data.items()}
    if a.val or a.test:
        split = {s: "train" for s in data}
        for s in filter(None, a.val.split(",")):
            split[s] = "val"
        for s in filter(None, a.test.split(",")):
            split[s] = "test"
    else:
        split = auto_split(list(data), sizes, a.seed)
    if "val" not in split.values():   # it phien qua: lay phien nho nhat ngoai train lam val
        cand = sorted((s for s in data if split[s] == "train"), key=sizes.get)
        if len(cand) > 1:
            split[cand[0]] = "val"

    if DS.exists():
        shutil.rmtree(DS)
    rnd = random.Random(a.seed)
    stats = defaultdict(lambda: [0, 0])
    for sub in ("train", "val", "test"):
        (DS / "images" / sub).mkdir(parents=True, exist_ok=True)
        (DS / "labels" / sub).mkdir(parents=True, exist_ok=True)
    for ses, pairs in data.items():
        sub = split[ses]
        empty = [p for p in pairs if not p[1].read_text(encoding="utf-8").strip()]
        full = [p for p in pairs if p not in empty]
        if sub == "train":
            rnd.shuffle(empty)
            empty = empty[:int(a.empty_ratio * max(1, len(full)))]
        for img, lab in full + empty:
            link(img, DS / "images" / sub / img.name)
            link(lab, DS / "labels" / sub / lab.name)
            stats[sub][0] += 1
            stats[sub][1] += sum(1 for ln in lab.read_text(encoding="utf-8").split("\n") if ln.strip())
            if sub == "train" and lab.read_text(encoding="utf-8").strip() and rnd.random() < a.degrade:
                im = degrade(cv2.imread(str(img)), rnd)
                cv2.imwrite(str(DS / "images" / sub / f"{img.stem}_dg.jpg"), im)
                shutil.copy2(lab, DS / "labels" / sub / f"{img.stem}_dg.txt")
                stats[sub][0] += 1
    yaml = (f"path: \"{DS.as_posix()}\"\ntrain: images/train\nval: images/val\ntest: images/test\n"
            f"names:\n  0: person\n")
    (DS / "data.yaml").write_text(yaml, encoding="utf-8")
    lines = ["phien,tap,buoi,so_anh"] + [f"{s},{split[s]},{day_part_of(s)},{sizes[s]}" for s in sorted(data)]
    (DS / "split.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for s in sorted(data):
        print(f"  {split[s]:5s} {day_part_of(s):5s} {sizes[s]:5d}  {s}")
    for sub in ("train", "val", "test"):
        print(f"{sub:5s}: {stats[sub][0]} anh, {stats[sub][1]} box")
    print(f"-> {DS / 'data.yaml'}")


if __name__ == "__main__":
    main()
