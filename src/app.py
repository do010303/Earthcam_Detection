"""Giao dien dem nguoi: chon video -> chon weight -> bam Dem. Video va ket qua hien ngay trong cua so.

  python src/app.py

Phim: SPACE = dung/phat    1 2 4 = toc do 1x 2x 4x    mui ten trai/phai = lui/toi 1 giay
      Shift + mui ten = lui/toi 2 giay
Tua va doi toc do chi doi cach XEM, so dem khong doi (xem src/player.py).
"""
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from common import ROOT, load_scene, open_video, scene_path, video_duration

SRC = Path(__file__).resolve().parent
TEN_CHIEU = {"toi_nha_hang": "Tới nhà hàng", "ve_quan_ca_phe": "Về quán cà phê"}


def find_models():
    """Ten hien thi -> duong dan. Model da train dung dau, roi den cac model goc."""
    out = {}
    for p in sorted((ROOT / "runs" / "train").glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        out[f"{p.parent.parent.name} (đã train cho camera này)"] = str(p)
    out["yolo26s.pt (model gốc, chưa train)"] = "yolo26s.pt"
    for p in sorted(ROOT.glob("*.pt")):
        if p.name != "yolo26s.pt":
            out[f"{p.name} (model gốc, chưa train)"] = str(p)
    return out


def mmss(t):
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Đếm người qua vạch - EarthCam")
        self.models = find_models()
        self.video = tk.StringVar()
        self.model = tk.StringVar(value=next(iter(self.models)))
        self.start = tk.StringVar()
        self.end = tk.StringVar()
        self.half = tk.BooleanVar(value=True)
        self.save = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Chọn video, chọn weight rồi bấm Đếm.")
        self.speed = tk.DoubleVar(value=1.0)
        self.timeline = self.replay = self.worker = self.photo = None
        self.summary = self.error = self.out_dir = None
        self.pos, self.t0, self.t1, self.wall = 0.0, 0.0, 1.0, 0.0
        self.playing = self.dirty = self.closing = self.shown_done = False
        self.view = (960, 540)
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(30, self.tick)

    # ------------------------------------------------------------ giao dien
    def _build(self):
        pad = {"padx": 6, "pady": 4}
        top = ttk.Frame(self)
        top.pack(fill="x", **pad)
        ttk.Label(top, text="Video").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.video).grid(row=0, column=1, sticky="we", **pad)
        ttk.Button(top, text="Chọn video", command=self.pick).grid(row=0, column=2, sticky="we")
        ttk.Label(top, text="Weight").grid(row=1, column=0, sticky="w")
        self.cb = ttk.Combobox(top, textvariable=self.model, values=list(self.models), state="readonly")
        self.cb.grid(row=1, column=1, sticky="we", **pad)
        ttk.Button(top, text="Chọn file .pt", command=self.pick_model).grid(row=1, column=2, sticky="we")
        self.btn = tk.Button(top, text="ĐẾM", font=("Segoe UI", 14, "bold"), bg="#1a7f37", fg="white",
                             width=9, command=self.run)
        self.btn.grid(row=0, column=3, rowspan=2, padx=8, sticky="ns")
        top.columnconfigure(1, weight=1)

        w = min(1280, self.winfo_screenwidth() - 60, int((self.winfo_screenheight() - 330) * 16 / 9))
        self.view = (w, int(w * 9 / 16))
        box = tk.Frame(self, width=self.view[0], height=self.view[1], bg="black")
        box.pack(**pad)
        box.pack_propagate(False)
        self.screen = tk.Label(box, bg="black", fg="#aaa", text="Video sẽ hiện ở đây", font=("Segoe UI", 13))
        self.screen.pack(fill="both", expand=True)

        bar = ttk.Frame(self)
        bar.pack(fill="x", **pad)
        self.slider = ttk.Scale(bar, from_=0, to=1, command=self.on_slide)
        self.slider.pack(side="left", fill="x", expand=True)
        self.clock = ttk.Label(bar, text="00:00 / 00:00", width=16, anchor="e")
        self.clock.pack(side="left")

        ctl = ttk.Frame(self)
        ctl.pack(**pad)
        for text, d in (("◀◀ 2s", -2), ("◀ 1s", -1)):
            ttk.Button(ctl, text=text, width=8, command=lambda d=d: self.jump(d)).pack(side="left", padx=2)
        self.pbtn = ttk.Button(ctl, text="Dừng hình", width=11, command=self.toggle)
        self.pbtn.pack(side="left", padx=2)
        for text, d in (("1s ▶", 1), ("2s ▶▶", 2)):
            ttk.Button(ctl, text=text, width=8, command=lambda d=d: self.jump(d)).pack(side="left", padx=2)
        ttk.Label(ctl, text="   Tốc độ xem:").pack(side="left")
        for v in (0.5, 1, 2, 4):
            ttk.Radiobutton(ctl, text=f"{v:g}x", value=float(v), variable=self.speed).pack(side="left", padx=3)

        self.res = tk.Label(self, text=" ", font=("Segoe UI", 15, "bold"))
        self.res.pack()
        bot = ttk.Frame(self)
        bot.pack(fill="x", **pad)
        ttk.Label(bot, textvariable=self.status, foreground="#555").pack(side="left")
        ttk.Button(bot, text="Mở thư mục kết quả", command=self.open_out).pack(side="right")
        self.more_btn = ttk.Button(bot, text="Cài đặt thêm ▾", command=self.toggle_more)
        self.more_btn.pack(side="right", padx=4)

        self.more = ttk.Frame(self)          # an mac dinh: binh thuong khong can dung toi
        ttk.Label(self.more, text="Chỉ đếm từ giây").pack(side="left")
        ttk.Entry(self.more, textvariable=self.start, width=6).pack(side="left", padx=3)
        ttk.Label(self.more, text="đến giây").pack(side="left")
        ttk.Entry(self.more, textvariable=self.end, width=6).pack(side="left", padx=3)
        ttk.Label(self.more, text="(để trống = cả video)").pack(side="left")
        ttk.Checkbutton(self.more, text="FP16 (nhanh hơn)", variable=self.half).pack(side="left", padx=8)
        ttk.Checkbutton(self.more, text="Lưu video kết quả", variable=self.save).pack(side="left")
        ttk.Button(self.more, text="Video quay màn hình: khoanh vùng camera", command=self.scene).pack(side="left", padx=8)
        ttk.Button(self.more, text="Về vạch mặc định", command=self.reset_scene).pack(side="left")

        for key, fn in (("<space>", self.toggle), ("<Left>", lambda: self.jump(-1)), ("<Right>", lambda: self.jump(1)),
                        ("<Shift-Left>", lambda: self.jump(-2)), ("<Shift-Right>", lambda: self.jump(2)),
                        ("1", lambda: self.speed.set(1.0)), ("2", lambda: self.speed.set(2.0)),
                        ("4", lambda: self.speed.set(4.0))):
            self.bind(key, lambda e, fn=fn: self.on_key(e, fn))

    def on_key(self, e, fn):
        if e.widget.winfo_class() not in ("TEntry", "Entry", "TButton", "Button", "TRadiobutton", "TCheckbutton"):
            fn()

    def toggle_more(self):
        if self.more.winfo_ismapped():
            self.more.pack_forget()
        else:
            self.more.pack(fill="x", padx=6, pady=4)

    # ------------------------------------------------------------ chon file, vach
    def pick(self):
        d = ROOT / "data" / "raw" / "songridan"
        if not d.exists():
            d = ROOT / "samples"  # chua quay gi: mo san thu muc video mau
        p = filedialog.askopenfilename(initialdir=d if d.exists() else ROOT, filetypes=[
            ("Video", "*.mkv *.mp4 *.avi *.mov *.webm *.ts"), ("Tất cả", "*.*")])
        if p:
            self.video.set(p)
            self.tell_scene()

    def tell_scene(self):
        if scene_path(self.video.get()).exists():
            self.status.set("Video này đang dùng vạch riêng đã đặt trước đó. Bỏ đi: Cài đặt thêm > Về vạch mặc định.")
        else:
            self.status.set("Dùng vạch mặc định của camera. Bấm Đếm.")

    def pick_model(self):
        p = filedialog.askopenfilename(initialdir=ROOT, filetypes=[("Weight YOLO", "*.pt")])
        if p:
            self.models[p] = p
            self.cb.config(values=list(self.models))
            self.model.set(p)

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def scene(self):
        if not self.video.get():
            return messagebox.showwarning("Thiếu video", "Chọn video trước.")
        subprocess.run([sys.executable, str(SRC / "scene.py"), self.video.get()])
        self.tell_scene()

    def reset_scene(self):
        if self.video.get():
            scene_path(self.video.get()).unlink(missing_ok=True)
            self.tell_scene()

    # ------------------------------------------------------------ dem (luong rieng)
    def run(self):
        if self.busy():                      # dang dem: nut nay la "Dung dem"
            self.timeline.stop = True
            return
        if not self.video.get():
            return messagebox.showwarning("Thiếu video", "Chọn video trước.")
        try:
            v = Path(self.video.get())
            start = float(self.start.get() or 0)
            end = float(self.end.get()) if self.end.get().strip() else None
            cap, _, _, W, H = open_video(v)
            cap.release()
            sc = load_scene(v, W, H)
            dur = video_duration(v)
        except ValueError:
            return messagebox.showerror("Lỗi", "Mốc thời gian phải là số giây, ví dụ 30.")
        except (SystemExit, OSError) as ex:
            return messagebox.showerror("Lỗi", str(ex))
        from player import Replay, Timeline
        if self.replay:
            self.replay.close()
        self.timeline = Timeline()
        self.replay = Replay(v, sc, self.timeline)
        self.summary = self.error = None
        self.shown_done = False
        self.t0, self.t1 = start, max(start + 0.1, min(end or dur, dur) if dur else end or start + 1)
        self.pos, self.playing, self.dirty = start, True, True
        self.slider.config(from_=self.t0, to=self.t1)
        self.out_dir = ROOT / "runs" / "count" / v.stem
        self.res.config(text=" ")
        self.btn.config(text="DỪNG ĐẾM", bg="#b42318")
        self.pbtn.config(text="Dừng hình")
        self.status.set("Đang nạp model (lần đầu mất khoảng 10-20 giây)...")
        kw = dict(model=self.models[self.model.get()], half=self.half.get(), start=start, end=end,
                  out_dir=self.out_dir, save_video=self.save.get(), quiet=True, on_result=self.timeline.add)
        self.worker = threading.Thread(target=self._work, args=(v, kw), daemon=True)
        self.worker.start()

    def _work(self, v, kw):
        try:
            from run import count_video
            self.summary = count_video(v, **kw)
        except BaseException as ex:          # ke ca SystemExit tu common.py
            self.error = f"{type(ex).__name__}: {ex}"

    # ------------------------------------------------------------ phat lai
    def toggle(self):
        self.playing = not self.playing
        if self.playing and self.pos >= self.t1 - 0.2:
            self.pos = self.t0
        self.pbtn.config(text="Dừng hình" if self.playing else "Phát tiếp")

    def jump(self, d):
        self.seek(self.pos + d)

    def on_slide(self, v):
        if abs(float(v) - self.pos) > 0.05:  # nguoi dung keo, khong phai do tick() dat
            self.seek(float(v))

    def seek(self, t):
        last = self.timeline.last_t() if self.timeline else None
        if last is not None:
            self.pos = max(self.t0, min(t, last))   # chi xem duoc toi cho may da dem
            self.dirty = True

    def tick(self):
        if self.closing:
            if not self.busy():
                return self.destroy()
            return self.after(50, self.tick)
        now = time.perf_counter()
        dt, self.wall = now - self.wall, now
        last = self.timeline.last_t() if self.timeline else None
        if last is not None:
            if self.playing:
                self.pos = min(self.pos + min(dt, 0.25) * self.speed.get(), last)
            if self.playing or self.dirty:
                self.dirty = False
                self.show()
            self.report(last)
        if not self.busy() and self.worker is not None and not self.shown_done:
            self.finish()
        spent = (time.perf_counter() - now) * 1000
        self.after(max(5, int(30 - spent)), self.tick)

    def show(self):
        img = self.replay.frame_at(self.pos)
        if img is None:
            return
        s = min(self.view[0] / img.shape[1], self.view[1] / img.shape[0])
        if s != 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.screen.config(image=self.photo, text="")

    def report(self, last):
        self.slider.set(self.pos)
        self.clock.config(text=f"{mmss(self.pos)} / {mmss(self.t1)}")
        if self.busy():
            self.res.config(text=self.count_text("Đang đếm", self.timeline.recs[-1][1]))
            self.status.set(f"Máy đã đếm tới {mmss(last)} / {mmss(self.t1)}. Có thể tua và đổi tốc độ, số đếm không đổi.")

    @staticmethod
    def count_text(head, counts):
        return f"{head}:   " + "     ".join(f"{TEN_CHIEU.get(k, k)}: {n}" for k, n in counts.items()) \
            + f"     Tổng: {sum(counts.values())}"

    def finish(self):
        self.shown_done = True
        self.btn.config(text="ĐẾM", bg="#1a7f37")
        if self.error:
            self.status.set("Có lỗi, chưa đếm được.")
            return messagebox.showerror("Lỗi", self.error)
        s = self.summary
        head = "Kết quả (dừng giữa chừng)" if s["stopped_early"] else "KẾT QUẢ"
        self.res.config(text=self.count_text(head, s["counts"]))
        self.status.set(f"Đếm xong ({s['proc_fps']} fps). Đã lưu vào {self.out_dir}")

    def open_out(self):
        if self.out_dir and Path(self.out_dir).exists():
            if sys.platform.startswith("win"):
                os.startfile(self.out_dir)
            else:
                subprocess.run(["xdg-open", str(self.out_dir)])

    def close(self):
        self.closing = True                  # cho luong dem dung han de file video ket qua khong hong
        if self.timeline:
            self.timeline.stop = True


if __name__ == "__main__":
    if any(x in sys.argv for x in ("-h", "--help")):
        print(__doc__)
        sys.exit(0)
    App().mainloop()
