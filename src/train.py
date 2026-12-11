"""Fine-tune YOLO tren du lieu camera (PLAN.md muc 5). GPU 6GB: batch 8 o imgsz 960.

  python src/train.py --model yolo26s.pt --imgsz 960 --name s960
  python src/train.py --model yolo26n.pt --imgsz 960 --name n960
  python src/train.py --model yolo26s.pt --imgsz 640 --name s640
  python src/train.py --test runs\\train\\s960\\weights\\best.pt     # mAP tren tap test

Het VRAM (CUDA out of memory): giam --batch 4. Ket qua: runs/train/<name>/
"""
import argparse
import json

from common import ROOT

DATA = ROOT / "data" / "dataset" / "data.yaml"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2, help="Windows: 2-4, cao qua de treo dataloader")
    ap.add_argument("--name", default="s960")
    ap.add_argument("--device", default=0)
    ap.add_argument("--optimizer", default="SGD")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--test", default=None, help="chi danh gia weights nay tren tap test")
    a = ap.parse_args()
    from ultralytics import YOLO

    if a.test:
        m = YOLO(a.test)
        r = m.val(data=a.data, split="test", imgsz=a.imgsz, batch=a.batch, device=a.device,
                  project=str(ROOT / "runs" / "test"), name=a.name, exist_ok=True)
        res = {"weights": a.test, "precision": r.box.mp, "recall": r.box.mr,
               "mAP50": r.box.map50, "mAP50_95": r.box.map}
        print(json.dumps(res, indent=2))
        (ROOT / "runs" / "test" / a.name / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    if a.resume:
        YOLO(str(ROOT / "runs" / "train" / a.name / "weights" / "last.pt")).train(resume=True)
        return

    YOLO(a.model).train(
        data=a.data, imgsz=a.imgsz, epochs=a.epochs, patience=a.patience, batch=a.batch,
        workers=a.workers, device=a.device, amp=True, cache=False,
        project=str(ROOT / "runs" / "train"), name=a.name, exist_ok=True,
        optimizer=a.optimizer, lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
        cos_lr=True, warmup_epochs=3,
        single_cls=True,
        # tang cuong (PLAN.md 4.4): anh sang, co gian (cua so thay quay to/nho), lat ngang
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.5, scale=0.5, translate=0.1, fliplr=0.5, degrees=0.0,
        mosaic=1.0, close_mosaic=10, mixup=0.0,
        plots=True, seed=0, deterministic=False,
    )


if __name__ == "__main__":     # bat buoc tren Windows (dataloader dung multiprocessing)
    main()
