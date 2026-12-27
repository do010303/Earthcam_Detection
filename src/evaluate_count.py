"""Cham sai so dem tren bo clip dem (PLAN.md muc 7).

  python src/evaluate_count.py data\\count_clips --model runs\\train\\s960\\weights\\best.pt --name s960
  python src/evaluate_count.py data\\count_clips --model yolo26s.pt --name coco_s   # baseline
  python src/evaluate_count.py data\\count_clips --name s960 --reuse                # khong chay lai, chi cham

Moi clip can co <clip>.gt.csv (tao bang manual_count.py). Ket qua: runs/eval/<name>/
  per_clip.csv, report.md (bang theo clip, theo buoi, tong; so dem thua / dem hut).
Sai so tuong doi = |may - tay| / tay, tinh RIENG tung chieu, muc tieu <= 5%.
Dem thua/hut: ghep tung lan may dem voi lan dem tay cung chieu trong cua so +-tol giay.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import ROOT, day_part_of, list_videos, read_csv, write_csv
from manual_count import gt_path
from run import add_common_args, count_video


def match_events(pred_t, gt_t, tol):
    """Ghep tham lam theo thoi gian. Tra ve (dung, thua, hut)."""
    pred_t, gt_t = sorted(pred_t), sorted(gt_t)
    used = [False] * len(gt_t)
    tp = 0
    for t in pred_t:
        best, bd = None, tol
        for j, g in enumerate(gt_t):
            if not used[j] and abs(g - t) <= bd:
                best, bd = j, abs(g - t)
        if best is not None:
            used[best] = True
            tp += 1
    return tp, len(pred_t) - tp, len(gt_t) - tp


def rel(p, g):
    return abs(p - g) / g if g else (0.0 if p == 0 else float("inf"))


def pct(x):
    return "inf" if x == float("inf") else f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--name", required=True, help="ten lan danh gia, vd: coco_s, s960_bytetrack")
    ap.add_argument("--tol", type=float, default=2.0, help="cua so ghep su kien, giay")
    ap.add_argument("--reuse", action="store_true", help="dung ket qua da chay trong runs/eval/<name>/clips")
    ap.add_argument("--save-video", action="store_true", help="luu video co ve de xem lai loi")
    add_common_args(ap)
    a = ap.parse_args()

    out = ROOT / "runs" / "eval" / a.name
    rows = []
    for v in list_videos(a.clips):
        gp = gt_path(v)
        if not gp.exists():
            print(f"Bo qua {v.name}: chua co {gp.name}")
            continue
        gt = read_csv(gp)
        rdir = out / "clips" / v.stem
        if not (a.reuse and (rdir / "summary.json").exists()):
            count_video(v, a.model, a.tracker, a.imgsz, a.conf, a.device, a.half, stride=a.stride,
                        cam=a.cam, out_dir=rdir, save_video=a.save_video, min_age=a.min_age,
                        relink=not a.no_relink, coast=not a.no_coast)
        summ = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
        pred = read_csv(rdir / "events.csv")
        for d in summ["counts"]:
            pt = [float(e["time_s"]) for e in pred if e["direction"] == d]
            gtt = [float(e["time_s"]) for e in gt if e["direction"] == d]
            tp, fp, fn = match_events(pt, gtt, a.tol)
            rows.append({"clip": v.stem, "day_part": day_part_of(v.stem), "direction": d,
                         "gt": len(gtt), "pred": len(pt), "abs_err": abs(len(pt) - len(gtt)),
                         "rel_err": round(rel(len(pt), len(gtt)), 4), "matched": tp,
                         "over": fp, "under": fn, "proc_fps": summ["proc_fps"]})
    if not rows:
        raise SystemExit("Khong co clip nao co ground truth.")
    write_csv(out / "per_clip.csv", rows, list(rows[0].keys()))

    dirs = list(dict.fromkeys(r["direction"] for r in rows))

    def agg(sel):
        res = {}
        for d in dirs:
            rs = [r for r in sel if r["direction"] == d]
            g, p = sum(r["gt"] for r in rs), sum(r["pred"] for r in rs)
            res[d] = (g, p, rel(p, g), sum(r["over"] for r in rs), sum(r["under"] for r in rs))
        return res

    L = [f"# Danh gia dem: {a.name}", "",
         f"Model `{a.model}`, tracker `{Path(a.tracker).name}`, imgsz {a.imgsz}, conf {a.conf}, "
         f"stride {a.stride}, tol ghep {a.tol}s", ""]
    L += ["## Tong", "", "| Chieu | Dem tay | May | Sai so | Dem thua | Dem hut | Dat <=5% |", "|---|---|---|---|---|---|---|"]
    for d, (g, p, e, o, u) in agg(rows).items():
        L.append(f"| {d} | {g} | {p} | {pct(e)} | {o} | {u} | {'co' if e <= 0.05 else 'KHONG'} |")
    L += ["", "## Theo buoi", "", "| Buoi | Chieu | Dem tay | May | Sai so | Thua | Hut |", "|---|---|---|---|---|---|---|"]
    by_part = defaultdict(list)
    for r in rows:
        by_part[r["day_part"]].append(r)
    for part, rs in sorted(by_part.items()):
        for d, (g, p, e, o, u) in agg(rs).items():
            L.append(f"| {part} | {d} | {g} | {p} | {pct(e)} | {o} | {u} |")
    L += ["", "## Theo clip", "", "| Clip | Chieu | Tay | May | Sai so | Thua | Hut | FPS |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['clip']} | {r['direction']} | {r['gt']} | {r['pred']} | {pct(r['rel_err'])} | "
                 f"{r['over']} | {r['under']} | {r['proc_fps']} |")
    L += ["", "Luu y: sai so tong co the dep nho dem thua bu dem hut. Xem cot Thua/Hut va video ket qua."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12 + len(dirs)]))
    print(f"\nChi tiet: {out / 'report.md'}")


if __name__ == "__main__":
    main()
