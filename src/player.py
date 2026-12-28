"""Phat lai ket qua dem: vua dem vua xem, tua lui/toi, doi toc do ma KHONG anh huong so dem.

May dem chay mot mach o luong rieng va ghi lai ket qua tung frame (Timeline). Phan phat doc lai video goc
va ve ket qua da ghi len, nen tua lui khong lam dem lai, khong dem hai lan.
"""
from bisect import bisect_right
from collections import deque

import cv2

from common import open_video
from run import draw_result

EPS = 1e-3


class Timeline:
    """Ket qua tung frame theo thoi gian. Luong dem goi add(), giao dien doc."""

    def __init__(self):
        self.ts, self.recs = [], []
        self.stop = False

    def add(self, t, items, counts, flash):
        self.recs.append((items, counts, flash))
        self.ts.append(t)                    # them sau cung: thay ts[k] thi chac chan da co recs[k]
        return not self.stop

    def last_t(self):
        return self.ts[-1] if self.ts else None

    def index(self, t):
        return bisect_right(self.ts, t + EPS) - 1

    def trails(self, k, n=30):
        ids = {it[0] for it in self.recs[k][0]}
        out = {i: deque(maxlen=n) for i in ids}
        for items, _, _ in self.recs[max(0, k - n + 1):k + 1]:
            for tid, _, _, foot in items:
                if tid in out:
                    out[tid].append(foot)
        return out


class Replay:
    """Doc video goc theo thoi diem va ve ket qua trong Timeline."""

    def __init__(self, video, scene, timeline):
        self.cap = open_video(video)[0]
        self.sc, self.tl = scene, timeline
        self.t, self.frame = None, None

    def _grab(self):
        if not self.cap.grab():
            return None
        return self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    def _seek(self, t):
        for back in (0.0, 2.0, 8.0, 1e9):    # nhay lo qua t thi lui xa hon
            self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - back) * 1000.0)
            pos = self._grab()
            if pos is not None and pos <= t + EPS:
                return pos
        return pos

    def frame_at(self, t):
        """Anh da ve tai frame cuoi cung da dem co thoi diem <= t; None neu chua co."""
        k = self.tl.index(t)
        if k < 0:
            return None
        want = self.tl.ts[k]
        if self.t is None or abs(want - self.t) > EPS:
            pos = self.t
            if pos is None or want < pos or want - pos > 5:
                pos = self._seek(want)
            while pos is not None and pos < want - EPS:
                pos = self._grab()
            if pos is None:
                self.t = None
                return None
            ok, frame = self.cap.retrieve()
            if not ok:
                self.t = None
                return None
            self.t, self.frame = pos, frame
        items, counts, flash = self.tl.recs[k]
        return draw_result(self.frame.copy(), self.sc, items, self.tl.trails(k), counts, flash, want)

    def close(self):
        self.cap.release()
