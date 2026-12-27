"""Luat dem cat vach (PLAN.md muc 3.4). Thuan Python, khong phu thuoc YOLO.

Moi track duoc dem toi da MOT lan, theo chieu cua lan cat vach dau tien, khi:
  1. phia (dau tich co huong) cua diem chan P doi tu phia da xac nhan sang phia doi dien,
  2. P ra khoi vung tre |d| >= band (tuong duong hai vach song song cach vach chinh +-band),
  3. doan noi hai diem xac nhan cat DOAN A-B (khong phai phan keo dai), co noi them margin,
  4. track da duoc thay it nhat min_age frame,
  5. track khong phai nguoi ngoi tren xe (ti le frame "rider" < 0.5).
Diem chan chong bi che: neu box dot ngot thap hon trunc_ratio * chieu cao trung vi gan day
(xe che phan chan, box chi con dau va than) thi uoc luong chan = dinh box + chieu cao trung vi.
Khong co buoc nay, diem chan nhay len qua vach va bi dem sai.
Them: noi lai ID (relink) khi tracker doi ID sat vach, de khong dem hut.
Them: ngoai suy (coast). Nguoi dang di toi vach ma bi mat dau truoc khi qua (bi che, di vao vung mo
tren kinh camera) duoc dem neu van toc cuoi cung dua ho qua doan A-B trong toi da coast_frames khung.
"""
import math
import statistics
from dataclasses import dataclass, field


@dataclass
class TrackState:
    tid: int
    first_frame: int
    last_frame: int
    last_pt: tuple
    n_seen: int = 0
    n_rider: int = 0
    side: int = 0               # phia da xac nhan (+1/-1), 0 = chua co
    side_pt: tuple = None       # diem cuoi cung khi con o phia da xac nhan
    counted: bool = False
    history: list = field(default_factory=list)
    heights: list = field(default_factory=list)
    n_trunc: int = 0
    last_t: float = 0.0
    first_pt: tuple = None      # diem chan luc track moi sinh
    recent: list = field(default_factory=list)   # (frame, x, y) gan day, de tinh van toc
    coasted: bool = False       # da xet ngoai suy cho lan mat dau nay


class LineCounter:
    def __init__(self, A, B, band_px, sign_to_direction, min_age=5, end_margin=0.02,
                 relink=True, relink_px=None, relink_frames=30, forget_frames=150, trunc_ratio=0.75,
                 coast_frames=25, coast_wait=15):
        self.A, self.B = (float(A[0]), float(A[1])), (float(B[0]), float(B[1]))
        self.L = math.hypot(self.B[0] - self.A[0], self.B[1] - self.A[1])
        self.band = float(band_px)
        self.dirs = sign_to_direction
        self.min_age = min_age
        self.end_margin = end_margin
        self.relink = relink
        self.relink_px = relink_px if relink_px is not None else max(20.0, 4 * band_px)
        self.relink_frames = relink_frames
        self.relink_zone = 6 * self.band
        self.forget_frames = forget_frames
        self.trunc_ratio = trunc_ratio
        self.coast_frames = coast_frames    # 0 = tat ngoai suy
        self.coast_wait = coast_wait
        self.n_coast = 0
        self.n_trunc = 0
        self.tracks = {}
        self.alias = {}          # id moi -> id goc (sau khi relink)
        self.counts = {sign_to_direction["+-"]: 0, sign_to_direction["-+"]: 0}
        self.events = []
        self.n_relink = 0

    # ------------------------------------------------------------ hinh hoc
    def signed_dist(self, P):
        (ax, ay), (bx, by) = self.A, self.B
        return ((bx - ax) * (P[1] - ay) - (by - ay) * (P[0] - ax)) / self.L

    def crossing_t(self, P, Q):
        """Vi tri giao diem cua doan PQ voi duong thang AB, tinh theo t tren AB (0=A, 1=B)."""
        dp, dq = self.signed_dist(P), self.signed_dist(Q)
        if dp == dq:
            return None
        a = dp / (dp - dq)
        X = (P[0] + a * (Q[0] - P[0]), P[1] + a * (Q[1] - P[1]))
        (ax, ay), (bx, by) = self.A, self.B
        return ((X[0] - ax) * (bx - ax) + (X[1] - ay) * (by - ay)) / (self.L ** 2)

    # ------------------------------------------------------------ cap nhat
    def _relink(self, P, frame, active):
        """Chi noi khi ID moi sinh SAT VACH va track cu CHUA dem: day la luc doi ID lam dem hut
        (track moi sinh o phia ben kia se khong bao gio doi phia). Khong noi vao track da dem,
        tranh nguoi khac di ngay sau bi thua huong trang thai 'da dem'."""
        if abs(self.signed_dist(P)) > self.relink_zone:
            return None
        best, best_d = None, self.relink_px
        for t, s in self.tracks.items():
            if t in active or s.counted or frame - s.last_frame > self.relink_frames:
                continue
            d = math.hypot(P[0] - s.last_pt[0], P[1] - s.last_pt[1])
            if d < best_d:
                best, best_d = t, d
        return best

    @staticmethod
    def _slope(pts, k):
        """Van toc (pixel/khung) theo toa do k, lay trung vi do doc cac cap diem de chiu duoc nhieu."""
        half = len(pts) // 2
        return statistics.median((b[k] - a[k]) / (b[0] - a[0]) for a, b in zip(pts[:half], pts[-half:]))

    def _coast(self, frame, t_sec, active):
        """Dem nguoi bi mat dau khi dang di toi vach, neu van toc cuoi cung dua ho qua doan A-B."""
        out = []
        for tid, s in self.tracks.items():
            gap = frame - s.last_frame
            if tid in active or gap < self.coast_wait or s.coasted:
                continue
            s.coasted = True
            if (s.counted or s.side == 0 or s.n_seen < max(self.min_age, 6) or len(s.recent) < 6
                    or s.n_rider * 2 >= s.n_seen):
                continue
            vx, vy = self._slope(s.recent, 1), self._slope(s.recent, 2)
            x, y = s.last_pt
            d0 = self.signed_dist((x, y))
            vd = self.signed_dist((x + vx, y + vy)) - d0
            if vd * s.side >= 0:                            # khong di ve phia vach
                continue
            need = (d0 * s.side + self.band) / abs(vd)      # so khung de ra khoi vung tre phia ben kia
            if need > self.coast_frames:
                continue
            # ID moi sinh sau do o CUNG phia, sat duong di du doan: la chinh nguoi nay, de ID moi tu cat vach
            if any(u.first_frame > s.last_frame and self.signed_dist(u.first_pt) * s.side > 0
                   and math.hypot(x + vx * (u.first_frame - s.last_frame) - u.first_pt[0],
                                  y + vy * (u.first_frame - s.last_frame) - u.first_pt[1]) < self.relink_px
                   for u in self.tracks.values()):
                continue
            Q = (x + vx * need, y + vy * need)
            tc = self.crossing_t(s.side_pt, Q)
            if tc is None or tc < -self.end_margin or tc > 1 + self.end_margin:
                continue
            direction = self.dirs["+-" if s.side > 0 else "-+"]
            s.counted = True
            self.counts[direction] += 1
            self.n_coast += 1
            ev = {"frame": int(round(s.last_frame + need)),
                  "time_s": round(s.last_t + need * (t_sec - s.last_t) / gap, 2), "track_id": tid, "raw_id": tid,
                  "direction": direction, "x": round(Q[0], 1), "y": round(Q[1], 1), "t_on_line": round(tc, 3)}
            self.events.append(ev)
            out.append(ev)
        return out

    def update(self, frame, t_sec, dets):
        """dets: list (track_id, (x1,y1,x2,y2), is_rider). Tra ve list su kien dem moi."""
        new_events = []
        active = {self.alias.get(r, r) for r, _, _ in dets}
        for raw_id, box, is_rider in dets:
            tid = self.alias.get(raw_id, raw_id)
            P = ((box[0] + box[2]) / 2.0, float(box[3]))    # trung diem canh day = vi tri chan
            st = self.tracks.get(tid)
            if st is None:
                old = self._relink(P, frame, active) if self.relink else None
                if old is not None:
                    self.alias[raw_id] = old
                    tid, st = old, self.tracks[old]
                    active.add(old)
                    self.n_relink += 1
                else:
                    st = TrackState(tid, frame, frame, P, first_pt=P)
                    self.tracks[tid] = st
            h = float(box[3] - box[1])
            if len(st.heights) >= 3:
                ref = statistics.median(st.heights)
                if h < self.trunc_ratio * ref:          # chan bi che: giu chieu cao cu
                    P = (P[0], float(box[1]) + ref)
                    st.n_trunc += 1
                    self.n_trunc += 1
                else:
                    st.heights.append(h)
            else:
                st.heights.append(h)
            if len(st.heights) > 15:
                st.heights.pop(0)
            st.n_seen += 1
            st.n_rider += int(bool(is_rider))
            st.last_frame, st.last_pt, st.last_t = frame, P, t_sec
            st.coasted = False
            st.recent.append((frame, P[0], P[1]))
            if len(st.recent) > 12:
                st.recent.pop(0)
            st.history.append(P)
            if len(st.history) > 60:
                st.history.pop(0)

            d = self.signed_dist(P)
            if abs(d) < self.band:
                continue                                    # trong vung tre: chua ket luan
            s = 1 if d > 0 else -1
            if st.side == 0:
                st.side, st.side_pt = s, P
                continue
            if s == st.side:
                st.side_pt = P
                continue
            # doi phia
            prev_pt = st.side_pt
            st.side, st.side_pt = s, P
            if st.counted or st.n_seen < self.min_age or st.n_rider * 2 >= st.n_seen:
                continue
            tc = self.crossing_t(prev_pt, P)
            if tc is None or tc < -self.end_margin or tc > 1 + self.end_margin:
                continue
            direction = self.dirs["+-" if s < 0 else "-+"]
            st.counted = True
            self.counts[direction] += 1
            ev = {"frame": frame, "time_s": round(t_sec, 2), "track_id": tid, "raw_id": raw_id,
                  "direction": direction, "x": round(P[0], 1), "y": round(P[1], 1),
                  "t_on_line": round(tc, 3)}
            self.events.append(ev)
            new_events.append(ev)

        if self.coast_frames:
            new_events += self._coast(frame, t_sec, active)

        # quen track qua cu
        for t in [t for t, s in self.tracks.items() if frame - s.last_frame > self.forget_frames]:
            del self.tracks[t]
        for k in [k for k, v in self.alias.items() if v not in self.tracks]:
            del self.alias[k]
        return new_events

    def state_of(self, raw_id):
        return self.tracks.get(self.alias.get(raw_id, raw_id))
