"""Bang toc do cac phien ban model (PLAN.md muc 6): Params, GFLOPs, do tre, FPS.

  python src/benchmark.py runs\\train\\s960\\weights\\best.pt runs\\train\\n960\\weights\\best.pt --video clip.mkv
  python src/benchmark.py best.pt --video clip.mkv --formats pt,half,onnx,engine

Dinh dang: pt (FP32), half (PyTorch FP16), onnx (ONNX Runtime), engine (TensorRT FP16, can cai TensorRT).
Do tren anh cat vung detect giong run.py. Do chinh xac (sai so dem) lay tu evaluate_count.py.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from common import ROOT, iter_frames, load_scene, open_video


def frames_for_bench(video, n, cam):
    cap, fps, total, W, H = open_video(video)
    sc = load_scene(video, W, H, cam)
    x1, y1, x2, y2 = sc.roi
    out = [np.ascontiguousarray(f[y1:y2, x1:x2]) for _, _, f in iter_frames(cap, fps, stride=max(1, total // n or 1))][:n]
    cap.release()
    return out


def bench(model, frames, imgsz, half, device, warmup=10):
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, quantize=16 if half else None, device=device, verbose=False)
    t = []
    for f in frames:
        t0 = time.perf_counter()
        model.predict(f, imgsz=imgsz, quantize=16 if half else None, device=device, verbose=False)
        t.append(time.perf_counter() - t0)
    ms = 1000 * float(np.median(t))
    return ms, 1000 / ms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--video", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--formats", default="pt,half,onnx")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default=0)
    ap.add_argument("--cam", default="songridan")
    ap.add_argument("--name", default="bench")
    a = ap.parse_args()
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    frames = frames_for_bench(a.video, a.n, a.cam)
    print(f"{len(frames)} anh {frames[0].shape[1]}x{frames[0].shape[0]}, imgsz {a.imgsz}")
    rows = ["| Model | Dinh dang | Params (M) | GFLOPs | Do tre (ms) | FPS | File (MB) |", "|---|---|---|---|---|---|---|"]
    for w in a.weights:
        base = YOLO(w)
        w = str(base.ckpt_path or w)              # duong dan that (model tai ve tu dong)
        params = sum(p.numel() for p in base.model.parameters()) / 1e6
        gflops = get_flops(base.model, a.imgsz)
        for fmt in a.formats.split(","):
            try:
                if fmt == "pt":
                    m, half, f = base, False, w
                elif fmt == "half":
                    m, half, f = base, True, w
                elif fmt == "onnx":
                    f = YOLO(w).export(format="onnx", imgsz=a.imgsz, dynamic=False, simplify=True)
                    m, half = YOLO(f, task="detect"), False
                elif fmt == "engine":
                    f = YOLO(w).export(format="engine", imgsz=a.imgsz, half=True, device=a.device)
                    m, half = YOLO(f, task="detect"), True
                else:
                    continue
                ms, fps = bench(m, frames, a.imgsz, half, a.device)
                size = Path(f).stat().st_size / 1e6
                label = Path(w).parent.parent.name if Path(w).name in ("best.pt", "last.pt") else Path(w).stem
                rows.append(f"| {label} | {fmt} | {params:.1f} | {gflops:.1f} | "
                            f"{ms:.1f} | {fps:.0f} | {size:.0f} |")
                print(rows[-1])
            except Exception as e:      # vd chua cai TensorRT
                print(f"{w} {fmt}: loi {type(e).__name__}: {e}")
    out = ROOT / "runs" / "bench"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
    print(f"-> {out / (a.name + '.md')}")


if __name__ == "__main__":
    main()
