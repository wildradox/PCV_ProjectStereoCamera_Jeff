"""
cek_skala.py - Diagnosis: apakah SKALA kalibrasi benar? (pisahkan masalah kalibrasi vs segmentasi)

TES 1 (tanpa video) - ukur kotak chessboard lewat triangulasi stereo, bandingkan dengan 25 mm:
    python cek_skala.py

    Hasil "ukuran kotak" harus ~25 mm (toleransi +-3%).
    - ~25 mm  -> kalibrasi & skala BENAR. Error besar ada di disparity/segmentasi (measure.py).
    - jauh beda (mis. 39 mm = x1.57) -> kalibrasi/skala SALAH: cek ukuran cetak kotak (penggaris),
      SQUARE_SIZE_MM, papan tidak datar, atau kamera bergeser setelah kalibrasi.

TES 2 (dengan video) - klik titik di video, baca jarak, bandingkan dengan meteran:
    python cek_skala.py --video video_stereo.mp4 --frame 40
    Klik di dada orang -> jarak harus ~200 cm (sesuai meteranmu). Klik di objek -> ~180 cm.
    Tombol: Q = keluar.
"""

import os
import glob
import argparse
import numpy as np
import cv2

from utils import (CHESSBOARD_INNER, SQUARE_SIZE_MM, CALIB_FILE, CALIB_LEFT_DIR, CALIB_RIGHT_DIR,
                   load_calibration, focal_and_baseline, baseline_mm, find_chessboard, to_gray)


def parse_args():
    p = argparse.ArgumentParser(description="Cek skala kalibrasi stereo.")
    p.add_argument("--calib", default=CALIB_FILE)
    p.add_argument("--left-dir", default=CALIB_LEFT_DIR)
    p.add_argument("--right-dir", default=CALIB_RIGHT_DIR)
    p.add_argument("--video", default=None, help="jika diisi: jalankan TES 2 (klik titik)")
    p.add_argument("--frame", type=int, default=40)
    p.add_argument("--scale", type=float, default=0.5, help="skala kerja TES 2")
    return p.parse_args()


# ----------------------------------------------------------------------------- TES 1
def triangulate_board(cl, cr, calib):
    """Sudut chessboard (piksel mentah kiri/kanan) -> koordinat 3D (mm) lewat P1/P2 hasil rectify."""
    ul = cv2.undistortPoints(cl, calib["K1"], calib["D1"], R=calib["R1"], P=calib["P1"]).reshape(-1, 2)
    ur = cv2.undistortPoints(cr, calib["K2"], calib["D2"], R=calib["R2"], P=calib["P2"]).reshape(-1, 2)
    d = ul[:, 0] - ur[:, 0]
    f, b = focal_and_baseline(calib)
    cx, cy = float(calib["P1"][0, 2]), float(calib["P1"][1, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.where(d > 0, f * b / d, np.nan)
    X = (ul[:, 0] - cx) * Z / f
    Y = (ul[:, 1] - cy) * Z / f
    return np.stack([X, Y, Z], axis=1), d


def square_size_mm(P3, pattern=CHESSBOARD_INNER):
    cols, rows = pattern
    g = P3.reshape(rows, cols, 3)
    h = np.linalg.norm(g[:, 1:] - g[:, :-1], axis=2)
    v = np.linalg.norm(g[1:] - g[:-1], axis=2)
    return float(np.nanmean(np.concatenate([h.ravel(), v.ravel()])))


def test_calib_images(args, calib):
    swap = bool(int(calib.get("swap", 0)))
    files = sorted(glob.glob(os.path.join(args.left_dir, "*.png")))
    if not files:
        raise FileNotFoundError(f"Tidak ada gambar di {args.left_dir}")
    f, b = focal_and_baseline(calib)
    print(f"Baseline = {b:.1f} mm ({b / 10:.1f} cm) | fokus rectify = {f:.0f} px | swap = {swap}")
    print(f"Ukuran kotak di program (SQUARE_SIZE_MM) = {SQUARE_SIZE_MM} mm\n")
    print(f"{'pasangan':<16}{'jarak papan':>13}{'ukuran kotak':>15}{'rasio':>8}")
    sizes, ratios = [], []
    for fl in files:
        name = os.path.basename(fl)
        fr = os.path.join(args.right_dir, name)
        if not os.path.isfile(fr):
            continue
        a, c = cv2.imread(fl), cv2.imread(fr)
        if a is None or c is None:
            continue
        if swap:
            a, c = c, a
        okL, cL = find_chessboard(to_gray(a), fast=False, refine=True)
        okR, cR = find_chessboard(to_gray(c), fast=False, refine=True)
        if not (okL and okR):
            continue
        P3, d = triangulate_board(cL, cR, calib)
        if np.isfinite(P3).all():
            s = square_size_mm(P3)
            zc = float(np.nanmedian(P3[:, 2])) / 10.0
            sizes.append(s)
            ratios.append(s / SQUARE_SIZE_MM)
            print(f"{name:<16}{zc:>10.0f} cm{s:>12.1f} mm{s / SQUARE_SIZE_MM:>8.3f}")
    if not sizes:
        print("Tidak ada pasangan valid (disparity <= 0 -> kiri/kanan tertukar?).")
        return
    r = float(np.median(ratios))
    print(f"\nMEDIAN ukuran kotak hasil triangulasi: {np.median(sizes):.2f} mm (seharusnya {SQUARE_SIZE_MM} mm), rasio {r:.3f}")
    if abs(r - 1) <= 0.03:
        print("KESIMPULAN: skala kalibrasi BENAR. Error besar berasal dari disparity/segmentasi di measure.py.")
    else:
        print(f"KESIMPULAN: skala kalibrasi SALAH (x{r:.2f}). Ukur kotak hasil cetak dengan penggaris; "
              "kalau bukan 25 mm, ubah SQUARE_SIZE_MM lalu jalankan ulang calibrate.py. "
              "Kalau memang 25 mm, curigai papan melengkung / kamera bergeser / kalibrasi jelek.")


# ----------------------------------------------------------------------------- TES 2
def test_video_click(args, calib):
    from utils import StereoSource, Rectifier
    from measure import make_sgbm, compute_disparity, scale_calibration, SGBM_DEFAULTS, disparity_color, sample_3d
    from utils import reproject_to_cm

    swap = bool(int(calib.get("swap", 0)))
    src = StereoSource(args.video, swap=swap)
    src.cap_l.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, l0, r0 = src.read()
    src.release()
    if not ok:
        raise RuntimeError("Gagal membaca frame.")
    rect = Rectifier(calib)
    lr, rr = rect.rectify(l0, r0)
    s = args.scale
    if s != 1.0:
        work = (int(round(lr.shape[1] * s)), int(round(lr.shape[0] * s)))
        lr = cv2.resize(lr, work, interpolation=cv2.INTER_AREA)
        rr = cv2.resize(rr, work, interpolation=cv2.INTER_AREA)
    cs = scale_calibration(calib, s)
    params = dict(SGBM_DEFAULTS)
    if s >= 0.99:
        params["num_disp"], params["block"] = 256, 9
    disp = compute_disparity(make_sgbm(params), to_gray(lr), to_gray(rr))
    pts = reproject_to_cm(disp, cs["Q"])
    vis = np.hstack([lr, disparity_color(disp, params["num_disp"])])
    W = lr.shape[1]
    print(f"Baseline {baseline_mm(calib):.1f} mm | disparity valid {np.mean(disp > 0) * 100:.0f}%")
    print("Klik titik pada gambar KIRI. Q = keluar.")

    def cb(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or x >= W:
            return
        p = sample_3d(pts, None, x, y)
        if p is None:
            print(f"({x},{y}) tidak ada disparity valid (area polos/hitam?)")
            return
        d = disp[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        d = d[d > 0]
        dmed = float(np.median(d)) if d.size else float("nan")
        print(f"({x},{y}) disparity {dmed:.1f} px | X={p[0]:.0f} Y={p[1]:.0f} Z={p[2]:.0f} cm | jarak={np.linalg.norm(p):.0f} cm")
        cv2.circle(vis, (x, y), 5, (0, 0, 255), -1)

    cv2.namedWindow("Klik titik", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Klik titik", cb)
    while True:
        cv2.imshow("Klik titik", vis)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


def main():
    args = parse_args()
    calib = load_calibration(args.calib)
    if args.video:
        test_video_click(args, calib)
    else:
        test_calib_images(args, calib)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError, IOError, KeyError) as e:
        print(f"ERROR: {e}")
