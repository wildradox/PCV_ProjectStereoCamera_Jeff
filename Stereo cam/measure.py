"""
measure.py - Disparity, jarak, dan pengukuran tinggi orang + dimensi objek dari video stereo.

Cara jalan:
    python measure.py --video video_stereo.mp4
    python measure.py --video video_stereo.mp4 --init-frame 40 --step 2
    python measure.py --video video_stereo.mp4 --manual           # mode klik titik (fallback akurat)
    python measure.py --video video_stereo.mp4 --person-roi 300,40,260,480 --object-roi 420,200,60,120 --no-show

Alur:
  1. Pada frame awal kamu menggambar kotak (selectROI): pertama ORANG (kepala sampai kaki),
     lalu OBJEK yang dipegang. (Mode --manual: klik 6 titik, lihat bagian MODE MANUAL.)
  2. Tiap frame: rectify -> SGBM disparity -> peta 3D (cm, lewat Q).
  3. Segmentasi orang  = piksel pada kedalaman yang sama dengan tubuh (pita +-45 cm), lantai
     dibuang dengan bidang lantai hasil RANSAC, ambil komponen terbesar.
     Segmentasi objek  = grabCut di frame awal -> histogram warna HSV; tiap frame digabung dengan
     pita kedalaman +-10 cm di sekitar posisi objek sebelumnya.
  4. Ukuran = jarak Euclidean 3D antar titik (median patch kecil agar tahan noise).
  5. Median/mean/std (outlier dibuang dengan IQR), CSV per frame, video hasil.

Tombol: SPASI = pause, S = screenshot, Q = keluar.
Jendela "Tuning SGBM" berisi trackbar untuk mengubah parameter disparity secara real-time.

Catatan penting (batasan fisik):
  - Objek hanya terlihat dari satu sisi, jadi "panjang/lebar/tinggi" adalah dimensi yang tampak
    dari kamera; ketebalan/kedalaman belakang objek tidak bisa diukur.
  - Jika kepala/kaki terpotong frame, tinggi orang ditandai TERPOTONG dan tidak dicatat.
  - Jarak > 300 cm ditandai peringatan karena error disparity membesar sebanding Z^2.
"""

import os
import csv
import sys
import argparse
import numpy as np
import cv2

from utils import (CALIB_FILE, MAX_RELIABLE_DISTANCE_CM, load_calibration, Rectifier, StereoSource,
                   reproject_to_cm, depth_cm_from_disparity, dist3d, summarize, put_label, to_gray,
                   baseline_mm, focal_and_baseline)

np.seterr(invalid="ignore")  # perbandingan dengan NaN (piksel tak valid) memang diharapkan

# =============================================================================
# KONFIGURASI
# =============================================================================
WORK_WIDTH_TARGET = 960          # lebar kerja per kamera bila --scale auto (lebih kecil = lebih cepat)

# Parameter awal SGBM (bisa diubah real-time lewat trackbar)
SGBM_DEFAULTS = dict(num_disp=128,   # kelipatan 16; rentang disparity yang dicari
                     block=7,        # ukuran blok (ganjil); resolusi tinggi -> blok lebih besar
                     uniq=10,        # uniquenessRatio: makin besar makin ketat (lebih banyak lubang)
                     speckle_win=100, speckle_range=2,
                     disp12=1,       # toleransi cek konsistensi kiri-kanan
                     prefilter=31)
MEDIAN_BLUR_KSIZE = 5            # filter median biasa pada disparity (0 = mati). 3 atau 5 untuk float32.

PERSON_DEPTH_BAND_CM = 45.0      # tebal pita kedalaman tubuh di sekitar median kedalaman
OBJECT_DEPTH_BAND_CM = 10.0
FLOOR_MARGIN_CM = 4.0            # piksel < ini di atas lantai dianggap lantai (noise disparity ~ 2-4 cm)
FLOOR_RANSAC_THRESH_CM = 4.0
HIST_THRESH = 20                 # ambang backprojection warna objek (0-255)
MIN_PERSON_AREA = 2000           # piksel (resolusi kerja)
MIN_OBJECT_AREA = 150
PATCH_RADII = (2, 4, 8, 14)      # radius patch untuk median 3D (2 -> 5x5)

CSV_COLUMNS = ["frame", "tinggi_orang", "panjang_obj", "lebar_obj", "tinggi_obj",
               "jarak_orang", "jarak_obj", "terpotong"]


# =============================================================================
# DISPARITY
# =============================================================================
def make_sgbm(p):
    """
    P1/P2 mengikuti rumus baku 8*c*bs^2 dan 32*c*bs^2 dengan c=3 (sesuai spesifikasi);
    nilai lebih besar = disparity lebih halus (kurang bergerigi). Dipakai pada gambar abu-abu.
    """
    bs = p["block"]
    nd = max(16, (int(p["num_disp"]) // 16) * 16)
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=nd, blockSize=bs,
        P1=8 * 3 * bs * bs, P2=32 * 3 * bs * bs,
        disp12MaxDiff=int(p["disp12"]), preFilterCap=int(p["prefilter"]),
        uniquenessRatio=int(p["uniq"]), speckleWindowSize=int(p["speckle_win"]),
        speckleRange=int(p["speckle_range"]), mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def compute_disparity(sgbm, gray_l, gray_r):
    """Output SGBM fixed-point (x16) -> dibagi 16. d <= 0 dianggap tidak valid (diisi 0)."""
    disp = sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0
    disp[disp <= 0] = 0
    if MEDIAN_BLUR_KSIZE in (3, 5):
        disp = cv2.medianBlur(disp, MEDIAN_BLUR_KSIZE)
    return disp


class Tuner:
    """Trackbar tuning parameter SGBM secara real-time."""
    WIN = "Tuning SGBM"

    def __init__(self, d):
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN, 520, 330)
        nop = lambda v: None
        cv2.createTrackbar("numDisp x16", self.WIN, d["num_disp"] // 16, 24, nop)
        cv2.createTrackbar("block (2n+1)", self.WIN, (d["block"] - 1) // 2, 11, nop)
        cv2.createTrackbar("uniqueness", self.WIN, d["uniq"], 30, nop)
        cv2.createTrackbar("speckleWin", self.WIN, d["speckle_win"], 300, nop)
        cv2.createTrackbar("speckleRange", self.WIN, d["speckle_range"], 8, nop)
        cv2.createTrackbar("disp12MaxDiff", self.WIN, d["disp12"], 20, nop)
        cv2.createTrackbar("preFilterCap", self.WIN, d["prefilter"], 63, nop)

    def params(self):
        g = lambda n: cv2.getTrackbarPos(n, self.WIN)
        return dict(num_disp=max(1, g("numDisp x16")) * 16,
                    block=2 * max(1, g("block (2n+1)")) + 1,
                    uniq=g("uniqueness"), speckle_win=g("speckleWin"),
                    speckle_range=max(1, g("speckleRange")), disp12=g("disp12MaxDiff"),
                    prefilter=max(1, g("preFilterCap")))


def disparity_color(disp, num_disp):
    vis = np.clip(disp / max(num_disp, 1) * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    color[disp <= 0] = 0  # piksel tak valid hitam
    return color


# =============================================================================
# GEOMETRI / SAMPLING 3D
# =============================================================================
def scale_calibration(calib, s):
    """
    Skalakan P1, P2, Q ke resolusi kerja (gambar diperkecil s kali).
    Jika gambar diperkecil s, fokus & pusat optik ikut s, disparity ikut s, baseline tetap.
    Q[3,2] (= -1/Tx) tidak berubah karena disparity yang masuk sudah berskala s.
    """
    S = np.diag([s, s, 1.0])
    c = dict(calib)
    c["P1"] = S @ calib["P1"]
    c["P2"] = S @ calib["P2"]
    Q = calib["Q"].copy().astype(np.float64)
    Q[:, 3] *= s              # kolom terakhir (-cx, -cy, f, (cx-cx')/Tx) ikut skala; Q[3,2] tetap
    c["Q"] = Q
    return c


def sample_3d(pts, mask, x, y, radii=PATCH_RADII, min_pts=4):
    """
    Median 3D (cm) di sekitar piksel (x,y). Jika mask diberikan hanya piksel di dalam mask
    yang dipakai (menghindari sampel dari latar belakang di tepi objek). Radius diperbesar
    bertahap bila piksel valid terlalu sedikit.
    """
    H, W = pts.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    for r in radii:
        x0, x1 = max(0, xi - r), min(W, xi + r + 1)
        y0, y1 = max(0, yi - r), min(H, yi + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        patch = pts[y0:y1, x0:x1].reshape(-1, 3)
        if mask is not None:
            patch = patch[mask[y0:y1, x0:x1].reshape(-1) > 0]
        v = np.all(np.isfinite(patch), axis=1)
        if v.sum() >= min_pts:
            return np.median(patch[v], axis=0)
    return None


def median_points(pts, ys, xs):
    p = pts[ys, xs]
    v = np.all(np.isfinite(p), axis=1)
    if v.sum() < 3:
        return None
    return np.median(p[v], axis=0)


def fit_floor_plane(pts, exclude_box, iters=300, seed=0):
    """
    Cari bidang lantai dengan RANSAC dari 40% bagian bawah gambar (di luar kolom orang).
    Mengembalikan (n, d) dengan n menghadap ke atas; tinggi di atas lantai = n.p + d (cm).
    Dipakai agar kaki tidak 'menyatu' dengan lantai pada segmentasi kedalaman.
    """
    H, W = pts.shape[:2]
    r0 = int(H * 0.6)
    sub = pts[r0:].copy()
    if exclude_box is not None:
        x, y, w, h = exclude_box
        sub[:, max(0, x - w // 4): min(W, x + w + w // 4)] = np.nan
    P = sub.reshape(-1, 3)
    ok = np.all(np.isfinite(P), axis=1) & (P[:, 2] > 40) & (P[:, 2] < 700)
    P = P[ok]
    if len(P) < 500:
        return None
    rng = np.random.default_rng(seed)
    if len(P) > 20000:
        P = P[rng.choice(len(P), 20000, replace=False)]
    best_n, best_count = None, 0
    for _ in range(iters):
        p0, p1, p2 = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n = n / nn
        if abs(n[1]) < 0.5:        # bukan bidang kira-kira horizontal -> bukan lantai
            continue
        cnt = int((np.abs(P @ n - n @ p0) < FLOOR_RANSAC_THRESH_CM).sum())
        if cnt > best_count:
            best_count, best_n, best_p0 = cnt, n, p0
    if best_n is None or best_count < 0.25 * len(P):
        return None
    inl = P[np.abs(P @ best_n - best_n @ best_p0) < FLOOR_RANSAC_THRESH_CM]
    c = inl.mean(axis=0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][-1]
    if n[1] > 0:                    # sumbu Y kamera mengarah ke bawah -> "atas" = Y negatif
        n = -n
    return n.astype(np.float32), float(-n @ c)


# =============================================================================
# SEGMENTASI
# =============================================================================
def expand_box(box, frac, shape, min_pad=20):
    x, y, w, h = box
    px, py = max(min_pad, int(w * frac)), max(min_pad, int(h * frac))
    H, W = shape[:2]
    return max(0, x - px), max(0, y - py), min(W, x + w + px), min(H, y + h + py)


def largest_component(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < min_area:
        return None
    return (labels == i).astype(np.uint8) * 255


def segment_person(Z, hfloor, z0, window, band=PERSON_DEPTH_BAND_CM):
    x0, y0, x1, y1 = window
    m = np.zeros(Z.shape, np.uint8)
    sub = np.abs(Z[y0:y1, x0:x1] - z0) < band
    if hfloor is not None:
        sub &= hfloor[y0:y1, x0:x1] > FLOOR_MARGIN_CM
    m[y0:y1, x0:x1] = sub.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return largest_component(m, MIN_PERSON_AREA)


def init_object(wl, pts, roi):
    """grabCut di dalam ROI objek -> mask awal, histogram warna HSV 3D, dan kedalaman awal."""
    x, y, w, h = roi
    mask = np.zeros(wl.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(wl, mask, (x, y, w, h), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        fg = np.zeros(wl.shape[:2], np.uint8)
    inside = np.zeros_like(fg)
    inside[y:y + h, x:x + w] = 1
    fg &= inside
    if fg.sum() < 0.15 * w * h:   # grabCut gagal -> pakai elips di tengah ROI sebagai cadangan
        fg = np.zeros_like(fg)
        cv2.ellipse(fg, (x + w // 2, y + h // 2), (max(1, w // 3), max(1, h // 3)), 0, 0, 360, 1, -1)
    hsv = cv2.cvtColor(wl, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], fg, [18, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
    zs = pts[..., 2][fg > 0]
    zs = zs[np.isfinite(zs)]
    z0 = float(np.median(zs)) if len(zs) > 10 else None
    return fg * 255, hist, z0


def segment_object(hsv, Z, z0, window, hist, band=OBJECT_DEPTH_BAND_CM):
    x0, y0, x1, y1 = window
    depth_ok = np.abs(Z[y0:y1, x0:x1] - z0) < band
    col_ok = np.ones_like(depth_ok)
    if hist is not None:
        bp = cv2.calcBackProject([hsv[y0:y1, x0:x1]], [0, 1, 2], hist, [0, 180, 0, 256, 0, 256], 1)
        bp = cv2.GaussianBlur(bp, (5, 5), 0)
        col_ok = bp > HIST_THRESH
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    result = None
    for use_color in (True, False):    # gagal dengan warna -> coba kedalaman saja
        sub = depth_ok & col_ok if use_color else depth_ok
        m = np.zeros(Z.shape, np.uint8)
        m[y0:y1, x0:x1] = sub.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        result = largest_component(m, MIN_OBJECT_AREA)
        if result is not None:
            break
    return result


# =============================================================================
# PENGUKURAN
# =============================================================================
def measure_person(mask, pts, plane):
    """Tinggi = jarak 3D titik tertinggi kepala ke titik terendah kaki (diproyeksikan ke lantai)."""
    H = mask.shape[0]
    ys, xs = np.nonzero(mask)
    ytop, ybot = int(ys.min()), int(ys.max())
    clipped = (ytop <= 2) or (ybot >= H - 3)

    ht = ys <= ytop + 3
    ft = ys >= ybot - 3
    head = median_points(pts, ys[ht], xs[ht])
    foot = median_points(pts, ys[ft], xs[ft])
    head_px = (int(np.median(xs[ht])), ytop)
    foot_px = (int(np.median(xs[ft])), ybot)

    if plane is not None and head is not None:
        n, d = plane
        clipped = ytop <= 2
        height = None if clipped else float(head @ n + d)
    else:
        height = None if clipped else dist3d(head, foot)

    allp = pts[ys, xs]
    v = np.all(np.isfinite(allp), axis=1)
    dist = float(np.linalg.norm(np.median(allp[v], axis=0))) if v.sum() > 10 else None
    return dict(height=height, dist=dist, clipped=clipped, head_px=head_px, foot_px=foot_px,
                bbox=cv2.boundingRect(mask))


def measure_object(mask, pts):
    """
    Panjang = sisi terpanjang minAreaRect, lebar = sisi terpendek (jarak 3D antar titik tengah
    sisi berhadapan), tinggi = jarak 3D ekstrem vertikal (titik teratas ke terbawah mask).
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    box = cv2.boxPoints(cv2.minAreaRect(c))
    mid = lambda a, b: (a + b) / 2.0
    p = lambda q: sample_3d(pts, mask, q[0], q[1])
    L1 = dist3d(p(mid(box[0], box[3])), p(mid(box[1], box[2])))   # sepanjang sisi b0->b1
    L2 = dist3d(p(mid(box[0], box[1])), p(mid(box[3], box[2])))   # sepanjang sisi b1->b2
    dims = [v for v in (L1, L2) if v is not None]
    panjang = max(dims) if dims else None
    lebar = min(dims) if len(dims) == 2 else None

    ys, xs = np.nonzero(mask)
    ytop, ybot = int(ys.min()), int(ys.max())
    xt, xb = float(np.median(xs[ys <= ytop + 2])), float(np.median(xs[ys >= ybot - 2]))
    tinggi = dist3d(sample_3d(pts, mask, xt, ytop), sample_3d(pts, mask, xb, ybot))

    allp = pts[ys, xs]
    v = np.all(np.isfinite(allp), axis=1)
    dist = float(np.linalg.norm(np.median(allp[v], axis=0))) if v.sum() > 10 else None
    return dict(panjang=panjang, lebar=lebar, tinggi=tinggi, dist=dist, box=box,
                top_px=(int(xt), ytop), bot_px=(int(xb), ybot))


# =============================================================================
# MODE MANUAL
# =============================================================================
MANUAL_LABELS = ["ujung ATAS kepala", "ujung BAWAH kaki", "objek: tepi KIRI", "objek: tepi KANAN",
                 "objek: tepi ATAS", "objek: tepi BAWAH"]


def click_points(img, labels, title="Klik titik"):
    """Mouse callback: klik titik sesuai urutan. U = batalkan klik terakhir, ENTER = selesai, ESC = batal."""
    pts = []

    def cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < len(labels):
            pts.append((x, y))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, cb)
    while True:
        vis = img.copy()
        for i, q in enumerate(pts):
            cv2.circle(vis, q, 4, (0, 0, 255), -1)
            put_label(vis, labels[i], (q[0] + 6, q[1] - 6), (0, 255, 255), 0.45)
        txt = f"Klik: {labels[len(pts)]}" if len(pts) < len(labels) else "Selesai - tekan ENTER"
        put_label(vis, txt + "   (U=undo, ESC=batal)", (10, 25), (0, 255, 0), 0.6)
        cv2.imshow(title, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            cv2.destroyWindow(title)
            return None
        if k in (13, 10) and len(pts) == len(labels):
            break
        if k == ord("u") and pts:
            pts.pop()
    cv2.destroyWindow(title)
    return pts


def measure_manual(pts, clicks):
    """Ukur dari 6 titik klik tetap (asumsi orang berdiri relatif diam; hasil dirata-rata antar frame)."""
    P = [sample_3d(pts, None, x, y) for x, y in clicks]
    head, foot, ol, orr, ot, ob = P
    h_person = dist3d(head, foot)
    wid = dist3d(ol, orr)
    hei = dist3d(ot, ob)
    dims = [v for v in (wid, hei) if v is not None]
    pj = max(dims) if dims else None
    lb = min(dims) if len(dims) == 2 else None
    mid_p = None if head is None or foot is None else (head + foot) / 2
    objs = [q for q in (ol, orr, ot, ob) if q is not None]
    mid_o = np.mean(objs, axis=0) if objs else None
    return dict(height=h_person, panjang=pj, lebar=lb, tinggi=hei,
                dist_p=None if mid_p is None else float(np.linalg.norm(mid_p)),
                dist_o=None if mid_o is None else float(np.linalg.norm(mid_o)))


# =============================================================================
# OVERLAY
# =============================================================================
def fmt(v):
    return "-" if v is None else f"{v:.1f}"


def draw_overlay(img, person, obj, warns, info):
    out = img.copy()
    if person is not None:
        x, y, w, h = person["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.line(out, person["head_px"], person["foot_px"], (0, 255, 255), 2)
        put_label(out, f"Tinggi: {fmt(person['height'])} cm", (x, max(18, y - 8)), (0, 255, 255), 0.6, 2)
        put_label(out, f"Jarak: {fmt(person['dist'])} cm", (x, y + h + 20), (0, 255, 0), 0.55)
    if obj is not None:
        pts = obj["box"].astype(np.int32)
        cv2.polylines(out, [pts], True, (255, 128, 0), 2)
        cv2.line(out, obj["top_px"], obj["bot_px"], (0, 128, 255), 1)
        bx, by = int(pts[:, 0].min()), int(pts[:, 1].min())
        put_label(out, f"P:{fmt(obj['panjang'])} L:{fmt(obj['lebar'])} T:{fmt(obj['tinggi'])} cm",
                  (bx, max(18, by - 8)), (255, 200, 0), 0.55, 2)
        put_label(out, f"Jarak obj: {fmt(obj['dist'])} cm", (bx, int(pts[:, 1].max()) + 20), (255, 200, 0), 0.5)
    for i, wmsg in enumerate(warns):
        put_label(out, wmsg, (10, 50 + 22 * i), (0, 0, 255), 0.55, 2)
    put_label(out, info, (10, 20), (255, 255, 255), 0.5)
    return out


def show_scaled(img, max_w=1700):
    if img.shape[1] > max_w:
        s = max_w / img.shape[1]
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


# =============================================================================
# MAIN
# =============================================================================
def parse_box(s):
    try:
        v = [int(float(t)) for t in s.split(",")]
        assert len(v) == 4 and v[2] > 0 and v[3] > 0
        return tuple(v)
    except Exception:
        raise argparse.ArgumentTypeError("format ROI: x,y,w,h (contoh 300,40,260,480)")


def parse_args():
    p = argparse.ArgumentParser(description="Pengukuran subjek dan objek dengan stereo camera.")
    p.add_argument("--video", default="video_stereo.mp4")
    p.add_argument("--calib", default=CALIB_FILE)
    p.add_argument("--scale", default="auto", help="auto atau angka (mis. 0.5, 1.0): skala resolusi kerja")
    p.add_argument("--init-frame", type=int, default=15, help="frame untuk memilih ROI")
    p.add_argument("--step", type=int, default=2, help="proses tiap N frame")
    p.add_argument("--max-frames", type=int, default=0, help="0 = sampai video habis")
    p.add_argument("--manual", action="store_true", help="mode klik 6 titik")
    p.add_argument("--person-roi", type=parse_box, default=None, help="x,y,w,h (koordinat resolusi kerja)")
    p.add_argument("--object-roi", type=parse_box, default=None)
    p.add_argument("--out-video", default="output_measured.mp4")
    p.add_argument("--csv", default="hasil_pengukuran.csv")
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    show = not args.no_show
    calib = load_calibration(args.calib)
    swap = bool(int(calib.get("swap", 0)))
    src = StereoSource(args.video, swap=swap)
    rect = Rectifier(calib)
    print(f"Baseline kalibrasi: {baseline_mm(calib):.1f} mm | swap kiri/kanan: {'ya' if swap else 'tidak'}")

    src.cap_l.set(cv2.CAP_PROP_POS_FRAMES, max(0, args.init_frame))
    ok, l0, r0 = src.read()
    if not ok:
        raise RuntimeError("Gagal membaca frame awal; cek --init-frame / file video.")
    eye_w = l0.shape[1]
    s = min(1.0, WORK_WIDTH_TARGET / eye_w) if args.scale == "auto" else float(args.scale)
    work = (int(round(eye_w * s)), int(round(l0.shape[0] * s)))
    calib_s = scale_calibration(calib, s)
    Qs = calib_s["Q"]
    print(f"Resolusi per kamera {eye_w}x{l0.shape[0]} -> kerja {work[0]}x{work[1]} (skala {s:.2f})")

    params = dict(SGBM_DEFAULTS)
    if s >= 0.99:
        params["num_disp"] = max(params["num_disp"], 256)
        params["block"] = max(params["block"], 9)
    tuner = Tuner(params) if show else None
    sgbm, last_params = make_sgbm(params), tuple(params.items())

    def prep(left, right):
        lr, rr = rect.rectify(left, right)
        if s != 1.0:
            lr = cv2.resize(lr, work, interpolation=cv2.INTER_AREA)
            rr = cv2.resize(rr, work, interpolation=cv2.INTER_AREA)
        return lr, rr

    def disparity_and_3d(lr, rr):
        nonlocal sgbm, last_params, params
        if tuner is not None:
            params = tuner.params()
            if tuple(params.items()) != last_params:
                sgbm, last_params = make_sgbm(params), tuple(params.items())
        d = compute_disparity(sgbm, to_gray(lr), to_gray(rr))
        return d, reproject_to_cm(d, Qs)

    # ---------- inisialisasi pada frame awal ----------
    wl, wr = prep(l0, r0)
    disp, pts = disparity_and_3d(wl, wr)
    zr = depth_cm_from_disparity(disp, calib_s)
    both = np.isfinite(zr) & np.isfinite(pts[..., 2])
    if both.sum() > 100:
        print(f"Cek Z: median |Z(f*B/d) - Z(reproject Q)| = {np.median(np.abs(zr[both] - pts[..., 2][both])):.3f} cm "
              f"(harus ~0)")
    valid_ratio = float(np.mean(disp > 0))
    print(f"Disparity valid di frame awal: {valid_ratio * 100:.0f}% piksel")
    if valid_ratio < 0.15:
        print("PERINGATAN: disparity valid sangat sedikit. Atur trackbar SGBM / cek fokus / pencahayaan.")

    state = {}
    manual_clicks = None
    if args.manual:
        if not show:
            raise RuntimeError("Mode --manual butuh jendela (jangan pakai --no-show).")
        manual_clicks = click_points(wl, MANUAL_LABELS, "Klik titik (frame awal)")
        if manual_clicks is None:
            print("Dibatalkan.")
            return
    else:
        pbox = args.person_roi
        obox = args.object_roi
        if pbox is None or obox is None:
            if not show:
                raise RuntimeError("Tanpa jendela, berikan --person-roi dan --object-roi (x,y,w,h).")
            cv2.namedWindow("ROI", cv2.WINDOW_NORMAL)
            if pbox is None:
                r = cv2.selectROI("ROI", put_label_copy(wl, "Gambar kotak ORANG (kepala sampai kaki), ENTER"), False, False)
                pbox = tuple(int(v) for v in r)
            if obox is None:
                r = cv2.selectROI("ROI", put_label_copy(wl, "Gambar kotak OBJEK yang dipegang (ketat), ENTER"), False, False)
                obox = tuple(int(v) for v in r)
            cv2.destroyWindow("ROI")
        if pbox[2] == 0 or pbox[3] == 0 or obox[2] == 0 or obox[3] == 0:
            raise RuntimeError("ROI kosong/dibatalkan.")
        print(f"ROI orang  (resolusi kerja): {pbox[0]},{pbox[1]},{pbox[2]},{pbox[3]}")
        print(f"ROI objek  (resolusi kerja): {obox[0]},{obox[1]},{obox[2]},{obox[3]}")
        print("(Gunakan --person-roi/--object-roi dengan nilai ini untuk mengulang tanpa memilih lagi.)")

        plane = fit_floor_plane(pts, pbox)
        print("Bidang lantai:", "ditemukan" if plane is not None else
              "TIDAK ditemukan (lantai kurang bertekstur/terlihat) - kaki mungkin terukur sedikit lebih rendah")
        hfloor = None if plane is None else np.tensordot(pts, plane[0], axes=([2], [0])) + plane[1]

        # kedalaman awal orang: strip tengah tubuh
        px, py, pw, ph = pbox
        zs = pts[py + int(0.2 * ph): py + int(0.8 * ph), px + int(0.35 * pw): px + int(0.65 * pw), 2]
        if hfloor is not None:
            hs = hfloor[py + int(0.2 * ph): py + int(0.8 * ph), px + int(0.35 * pw): px + int(0.65 * pw)]
            zs = zs[hs > FLOOR_MARGIN_CM]
        zs = zs[np.isfinite(zs)]
        if len(zs) < 20:
            raise RuntimeError("Tidak ada disparity valid pada ROI orang. Tuning SGBM, perbaiki pencahayaan, "
                               "atau pakai pakaian bertekstur / mode --manual.")
        z_person = float(np.median(zs))
        omask, ohist, z_obj = init_object(wl, pts, obox)
        if z_obj is None:
            raise RuntimeError("Tidak ada disparity valid pada ROI objek (objek polos/terlalu dekat?). "
                               "Coba --manual atau tuning SGBM.")
        print(f"Kedalaman awal: orang {z_person:.0f} cm, objek {z_obj:.0f} cm")
        state = dict(plane=plane, z_person=z_person, z_obj=z_obj, ohist=ohist,
                     person_box=pbox, obj_box=obox, obj_lost=0, plane_tried=0)

    # ---------- siapkan keluaran ----------
    writer = None
    fps_out = max(1.0, src.fps / max(1, args.step))
    rows, series = [], {k: [] for k in CSV_COLUMNS[1:7]}
    clipped_count = 0
    n_proc = 0
    frame_idx = max(0, args.init_frame) - 1
    pending = (l0, r0)
    paused_shot = 0
    quit_flag = False

    try:
        while not quit_flag:
            if pending is not None:
                left, right = pending
                pending = None
                frame_idx += 1
            else:
                ok, left, right = src.read()
                if not ok:
                    break
                frame_idx += 1
                if (frame_idx - args.init_frame) % max(1, args.step) != 0:
                    continue
            if args.max_frames and n_proc >= args.max_frames:
                break

            wl, wr = prep(left, right)
            disp, pts = disparity_and_3d(wl, wr)
            warns = []
            person = obj = None
            res = dict(tinggi_orang=None, panjang_obj=None, lebar_obj=None, tinggi_obj=None,
                       jarak_orang=None, jarak_obj=None, terpotong=0)

            if args.manual:
                m = measure_manual(pts, manual_clicks)
                res.update(tinggi_orang=m["height"], panjang_obj=m["panjang"], lebar_obj=m["lebar"],
                           tinggi_obj=m["tinggi"], jarak_orang=m["dist_p"], jarak_obj=m["dist_o"])
                vis_l = wl.copy()
                for i, q in enumerate(manual_clicks):
                    cv2.circle(vis_l, q, 4, (0, 0, 255), -1)
                cv2.line(vis_l, manual_clicks[0], manual_clicks[1], (0, 255, 255), 2)
                put_label(vis_l, f"Tinggi: {fmt(m['height'])} cm", (manual_clicks[0][0] + 8, manual_clicks[0][1]),
                          (0, 255, 255), 0.6, 2)
                put_label(vis_l, f"Obj P:{fmt(m['panjang'])} L:{fmt(m['lebar'])} T:{fmt(m['tinggi'])} cm",
                          (manual_clicks[2][0], max(20, manual_clicks[4][1] - 10)), (255, 200, 0), 0.55, 2)
                vis_l = draw_overlay(vis_l, None, None, [], f"frame {frame_idx} | MANUAL")
            else:
                # coba cari bidang lantai lagi bila awalnya gagal
                if state["plane"] is None and n_proc - state["plane_tried"] >= 15:
                    state["plane_tried"] = n_proc
                    state["plane"] = fit_floor_plane(pts, state["person_box"])
                plane = state["plane"]
                hfloor = None if plane is None else np.tensordot(pts, plane[0], axes=([2], [0])) + plane[1]
                Z = pts[..., 2]

                # --- orang ---
                win = expand_box(state["person_box"], 0.25, Z.shape, 30)
                pmask = segment_person(Z, hfloor, state["z_person"], win)
                if pmask is not None:
                    person = measure_person(pmask, pts, plane)
                    state["person_box"] = person["bbox"]
                    if person["dist"] is not None:
                        # kedalaman diperbarui pelan-pelan agar tahan noise tapi mengikuti gerakan
                        zm = np.nanmedian(Z[pmask > 0])
                        if np.isfinite(zm):
                            state["z_person"] = 0.7 * state["z_person"] + 0.3 * float(zm)
                    if person["bbox"][2] * person["bbox"][3] > 0.6 * Z.shape[0] * Z.shape[1]:
                        warns.append("MASK ORANG TERLALU BESAR (latar terlalu dekat?)")
                    if person["clipped"]:
                        warns.append("KEPALA/KAKI TERPOTONG FRAME - tinggi tidak dicatat")
                        res["terpotong"] = 1
                        clipped_count += 1
                    res["tinggi_orang"], res["jarak_orang"] = person["height"], person["dist"]
                else:
                    warns.append("orang tidak tersegmentasi (disparity gagal?)")

                # --- objek ---
                hsv = cv2.cvtColor(wl, cv2.COLOR_BGR2HSV)
                if state["obj_lost"] > 5 and person is not None:
                    bx, by, bw, bh = person["bbox"]
                    owin = (bx, by, bx + bw, by + bh)           # kehilangan jejak -> cari di seluruh tubuh
                else:
                    owin = expand_box(state["obj_box"], 0.35, Z.shape, 25)
                omask = segment_object(hsv, Z, state["z_obj"], owin, state["ohist"])
                if omask is not None:
                    cand = measure_object(omask, pts)
                    zm = float(np.nanmedian(Z[omask > 0]))
                    z_ref = state["z_person"]
                    depth_ok = np.isfinite(zm) and (z_ref - 80.0) < zm < (z_ref + 5.0)
                    size_ok = cand is not None and cand["panjang"] is not None and cand["panjang"] < 60.0
                    if depth_ok and size_ok:
                        obj = cand
                        state["obj_box"] = cv2.boundingRect(omask)
                        state["obj_lost"] = 0
                        state["z_obj"] = 0.6 * state["z_obj"] + 0.4 * zm
                        res.update(panjang_obj=obj["panjang"], lebar_obj=obj["lebar"],
                                  tinggi_obj=obj["tinggi"], jarak_obj=obj["dist"])
                if obj is None:
                    state["obj_lost"] += 1
                    if state["obj_lost"] > 5:
                        state["z_obj"] = state["z_person"] - 20.0   # cari ulang di depan badan
                    warns.append("objek tidak valid / hilang")

                vis_l = draw_overlay(wl, person, obj, warns,
                                     f"frame {frame_idx} | SGBM nd={params['num_disp']} bs={params['block']}")

            for key in ("jarak_orang", "jarak_obj"):
                if res[key] is not None and res[key] > MAX_RELIABLE_DISTANCE_CM:
                    put_label(vis_l, f"PERINGATAN: {key} > {MAX_RELIABLE_DISTANCE_CM:.0f} cm, akurasi turun",
                              (10, vis_l.shape[0] - 14), (0, 0, 255), 0.55, 2)

            rows.append([frame_idx] + [None if res[k] is None else round(float(res[k]), 3) if k != "terpotong" else res[k]
                                       for k in CSV_COLUMNS[1:]])
            for k in series:
                series[k].append(res[k])
            n_proc += 1

            comp = np.hstack([vis_l, disparity_color(disp, params["num_disp"])])
            if writer is None:
                writer = cv2.VideoWriter(args.out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps_out,
                                         (comp.shape[1], comp.shape[0]))
                if not writer.isOpened():
                    print(f"PERINGATAN: gagal membuat {args.out_video}; video hasil tidak disimpan.")
                    writer = False
            if writer:
                writer.write(comp)

            if show:
                cv2.imshow("Pengukuran (kiri: overlay | kanan: disparity)", show_scaled(comp))
                key = cv2.waitKey(1) & 0xFF
                paused = False
                while True:
                    if key == ord("q"):
                        quit_flag = True
                        break
                    if key == ord("s"):
                        paused_shot += 1
                        fn = f"screenshot_{paused_shot:03d}.png"
                        cv2.imwrite(fn, comp)
                        print("Screenshot:", fn)
                    if key == 32:
                        paused = not paused
                        if paused:
                            print("PAUSE (tekan SPASI untuk lanjut)")
                    if not paused:
                        break
                    key = cv2.waitKey(0) & 0xFF
            if n_proc % 25 == 0:
                print(f"  diproses {n_proc} frame (frame video {frame_idx})")
    except KeyboardInterrupt:
        print("Dihentikan pengguna; menyimpan hasil sementara...")
    finally:
        src.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    # ---------- simpan & ringkasan ----------
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])

    print(f"\nFrame diproses: {n_proc} | frame terpotong: {clipped_count}")
    print(f"{'ukuran (cm)':<14}{'n':>5}{'median':>10}{'mean':>10}{'std':>8}")
    for k in CSV_COLUMNS[1:7]:
        st = summarize(series[k])
        print(f"{k:<14}{st['n']:>5}{st['median']:>10.1f}{st['mean']:>10.1f}{st['std']:>8.2f}")
    print(f"\nCSV: {args.csv}" + (f" | video: {args.out_video}" if writer is not None else ""))
    print("Lanjut: isi ground_truth.json, lalu python evaluate.py")


def put_label_copy(img, text):
    out = img.copy()
    put_label(out, text, (10, 25), (0, 255, 0), 0.6, 2)
    return out


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError, IOError, KeyError) as e:
        print(f"ERROR: {e}")
        sys.exit(1)
