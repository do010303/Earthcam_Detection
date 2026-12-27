"""Kiem tra luat dem. Chay: python tests/test_counter.py  (hoac pytest)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from counter import LineCounter  # noqa: E402

DIRS = {"+-": "len", "-+": "xuong"}


def box_at(x, y, h=60):
    """Box co chan tai (x, y)."""
    return (x - 10, y - h, x + 10, y)


def make():
    # vach ngang y=100, x tu 0 den 200. Phia duoi (y>100) co dau +.
    return LineCounter((0, 100), (200, 100), band_px=5, sign_to_direction=DIRS, min_age=3)


def walk(c, tid, xs, ys, start=0, rider=False):
    for k, (x, y) in enumerate(zip(xs, ys)):
        c.update(start + k, (start + k) / 25, [(tid, box_at(x, y), rider)])


def test_cat_vach_mot_chieu():
    c = make()
    walk(c, 1, [100] * 20, range(140, 60, -4))
    assert c.counts == {"len": 1, "xuong": 0}


def test_chieu_nguoc():
    c = make()
    walk(c, 1, [100] * 20, range(60, 140, 4))
    assert c.counts == {"len": 0, "xuong": 1}


def test_dung_rung_tren_vach_khong_dem():
    c = make()
    walk(c, 1, [100] * 40, [100 + (3 if k % 2 else -3) for k in range(40)])
    assert sum(c.counts.values()) == 0


def test_qua_roi_quay_lai_chi_tinh_mot():
    c = make()
    ys = list(range(140, 60, -4)) + list(range(60, 140, 4)) + list(range(140, 60, -4))
    walk(c, 1, [100] * len(ys), ys)
    assert c.counts == {"len": 1, "xuong": 0}


def test_cat_ngoai_doan_AB_khong_dem():
    c = make()
    walk(c, 1, [300] * 20, range(140, 60, -4))
    assert sum(c.counts.values()) == 0


def test_track_qua_ngan_khong_dem():
    c = make()
    walk(c, 1, [100, 100], [110, 90])
    assert sum(c.counts.values()) == 0


def test_doi_id_tai_vach_khong_dem_doi():
    c = make()
    walk(c, 1, [100] * 8, range(140, 108, -4))          # ID 1 den sat vach
    walk(c, 2, [100] * 12, range(104, 56, -4), start=10)  # tracker cap ID 2 ngay canh do
    assert c.counts == {"len": 1, "xuong": 0}, c.counts
    assert c.n_relink == 1


def test_nguoi_sau_khong_thua_huong_da_dem():
    c = make()
    walk(c, 1, [100] * 20, range(140, 60, -4))          # nguoi 1 qua, duoc dem, roi mat
    walk(c, 2, [100] * 20, range(104, 24, -4), start=21)  # nguoi 2 sinh ngay sau, gan vach
    assert c.counts["len"] == 1                          # nguoi 2 sinh trong vung, phia + chua xac nhan
    c2 = make()
    walk(c2, 1, [100] * 20, range(140, 60, -4))
    walk(c2, 2, [100] * 20, range(140, 60, -4), start=21)
    assert c2.counts["len"] == 2, c2.counts


def test_hai_nguoi_cung_luc():
    c = make()
    for k, y in enumerate(range(140, 60, -4)):
        c.update(k, k / 25, [(1, box_at(50, y), False), (2, box_at(150, 200 - y), False)])
    assert c.counts == {"len": 1, "xuong": 1}


def test_xe_che_chan_khong_dem_sai():
    """Nguoi dung o phia + (chan y=120). Xe che chan: box chi con 25px phia tren, day box len y=85."""
    c = make()
    for k in range(10):
        c.update(k, k / 25, [(1, box_at(100, 120), False)])
    for k in range(10, 30):
        c.update(k, k / 25, [(1, (90, 60, 110, 85), False)])
    assert sum(c.counts.values()) == 0, c.counts
    assert c.n_trunc == 20


def test_nguoi_di_xe_khong_dem():
    c = make()
    walk(c, 1, [100] * 20, range(140, 60, -4), rider=True)
    assert sum(c.counts.values()) == 0


def test_mat_dau_khi_dang_toi_vach_van_dem():
    """Di toi vach roi bien mat o cach vach 12px (di vao vung mo), khong hien lai."""
    c = make()
    walk(c, 1, [100] * 8, range(140, 108, -4))
    for k in range(8, 40):
        c.update(k, k / 25, [])
    assert c.counts == {"len": 1, "xuong": 0}, c.counts
    assert c.n_coast == 1


def test_dung_yen_roi_mat_dau_khong_dem():
    c = make()
    walk(c, 1, [100] * 12, [112] * 12)
    for k in range(12, 60):
        c.update(k, k / 25, [])
    assert sum(c.counts.values()) == 0, c.counts


def test_mat_dau_roi_hien_lai_id_moi_khong_dem_doi():
    """Mat dau truoc vach, 4 khung sau hien lai voi ID moi van o phia cu roi cat vach."""
    c = make()
    walk(c, 1, [100] * 8, range(180, 148, -4))
    walk(c, 2, [100] * 24, range(132, 36, -4), start=12)
    for k in range(36, 80):
        c.update(k, k / 25, [])
    assert c.counts == {"len": 1, "xuong": 0}, c.counts


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("OK  ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(fails)
