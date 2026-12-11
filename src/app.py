"""Giao dien demo luc bao ve (Windows): chon video thay quay -> dat vach -> dem -> xem ket qua.

  python src/app.py

1. "Chon video": file video thay quay man hinh.
2. "Dat vach": keo chon vung video EarthCam, kiem tra vach, ENTER luu (src/scene.py).
3. Dien doan can dem (giay bat dau/ket thuc, de trong = ca video), bam "Dem".
   Cua so video hien box, ID, vach, bo dem; q = dung, space = tam dung.
4. Ket qua: so dem tung chieu, nut mo thu muc (video co ve + events.csv de doi chieu voi thay).
"""
import json
import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from common import ROOT, scene_path

SRC = Path(__file__).resolve().parent


def find_models():
    found = sorted((ROOT / "runs" / "train").glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p) for p in found] + ["yolo26s.pt", "yolo26n.pt"]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Dem nguoi qua vach - EarthCam")
        self.geometry("720x380")
        self.video = tk.StringVar()
        self.model = tk.StringVar()
        self.start = tk.StringVar(value="")
        self.end = tk.StringVar(value="")
        self.show = tk.BooleanVar(value=True)
        self.half = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Chon video de bat dau.")
        self.out_dir = None
        pad = {"padx": 8, "pady": 5}

        f = ttk.Frame(self)
        f.pack(fill="both", expand=True, **pad)
        ttk.Label(f, text="Video:").grid(row=0, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.video, width=70).grid(row=0, column=1, sticky="we")
        ttk.Button(f, text="Chon video", command=self.pick).grid(row=0, column=2, **pad)
        ttk.Label(f, text="Model:").grid(row=1, column=0, sticky="w")
        models = find_models()
        self.model.set(models[0])
        ttk.Combobox(f, textvariable=self.model, values=models, width=67).grid(row=1, column=1, sticky="we")
        ttk.Button(f, text="Dat vach", command=self.scene).grid(row=1, column=2, **pad)
        g = ttk.Frame(f)
        g.grid(row=2, column=1, sticky="w")
        ttk.Label(g, text="Bat dau (giay):").pack(side="left")
        ttk.Entry(g, textvariable=self.start, width=8).pack(side="left", padx=4)
        ttk.Label(g, text="Ket thuc (giay):").pack(side="left")
        ttk.Entry(g, textvariable=self.end, width=8).pack(side="left", padx=4)
        ttk.Checkbutton(g, text="Hien video", variable=self.show).pack(side="left", padx=8)
        ttk.Checkbutton(g, text="FP16", variable=self.half).pack(side="left")
        self.btn = ttk.Button(f, text="Dem", command=self.run)
        self.btn.grid(row=3, column=1, sticky="w", **pad)
        ttk.Button(f, text="Mo thu muc ket qua", command=self.open_out).grid(row=3, column=2, **pad)
        self.res = tk.Label(f, text="", font=("Segoe UI", 16, "bold"), justify="left")
        self.res.grid(row=4, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(f, textvariable=self.status, foreground="#555").grid(row=5, column=0, columnspan=3, sticky="w")
        f.columnconfigure(1, weight=1)

    def pick(self):
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mkv *.mp4 *.avi *.mov *.webm"), ("Tat ca", "*.*")])
        if p:
            self.video.set(p)
            has = scene_path(p).exists()
            self.status.set("Da co vach cho video nay." if has else "Chua dat vach: bam 'Dat vach' (khuyen nghi).")

    def scene(self):
        if not self.video.get():
            return messagebox.showwarning("Thieu video", "Chon video truoc.")
        subprocess.run([sys.executable, str(SRC / "scene.py"), self.video.get()])
        self.status.set("Da luu vach." if scene_path(self.video.get()).exists() else "Chua luu vach.")

    def run(self):
        if not self.video.get():
            return messagebox.showwarning("Thieu video", "Chon video truoc.")
        if not scene_path(self.video.get()).exists() and not messagebox.askyesno(
                "Chua dat vach", "Video nay chua co vach rieng. Dung vach mac dinh (coi ca khung hinh la video)?"):
            return
        self.btn.config(state="disabled")
        self.status.set("Dang dem... (q trong cua so video de dung)")
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        try:
            v = Path(self.video.get())
            self.out_dir = ROOT / "runs" / "count" / v.stem
            cmd = [sys.executable, str(SRC / "run.py"), str(v), "--model", self.model.get(),
                   "--out", str(self.out_dir.parent)]
            if self.start.get().strip():
                cmd += ["--start", str(float(self.start.get()))]
            if self.end.get().strip():
                cmd += ["--end", str(float(self.end.get()))]
            if self.show.get():
                cmd.append("--show")
            if self.half.get():
                cmd.append("--half")
            sf = self.out_dir / "summary.json"
            if sf.exists():
                sf.unlink()
            subprocess.run(cmd, check=True)
            summ = json.loads(sf.read_text(encoding="utf-8"))
            txt = "\n".join(f"{k}: {n}" for k, n in summ["counts"].items()) + f"\nTong: {summ['total']}"
            self.after(0, lambda: (self.res.config(text=txt),
                                   self.status.set(f"Xong ({summ['proc_fps']} fps). Ket qua: {self.out_dir}")))
        except Exception as ex:
            msg = f"{type(ex).__name__}: {ex}"
            self.after(0, lambda: messagebox.showerror("Loi", msg))
        finally:
            self.after(0, lambda: self.btn.config(state="normal"))

    def open_out(self):
        if self.out_dir and Path(self.out_dir).exists():
            if sys.platform.startswith("win"):
                os.startfile(self.out_dir)
            else:
                subprocess.run(["xdg-open", str(self.out_dir)])


if __name__ == "__main__":
    if any(x in sys.argv for x in ("-h", "--help")):
        print(__doc__)
        sys.exit(0)
    App().mainloop()
