"""
rectify_demo.py - Bukti rectification: titik yang sama berada di baris yang sama.

Cara jalan:
    python rectify_demo.py --video video_stereo.mp4 --frame 60   # paling bagus (ada orang & objek)
    python rectify_demo.py                                       # pakai pasangan gambar kalibrasi
    python rectify_demo.py --pair 3 --no-show

Hasil:
  rectified_proof.png        : kiri|kanan SESUDAH rectify + garis hijau tiap 40 px
  before_rectification.png   : kiri|kanan SEBELUM rectify (pembanding)
  Terminal                   : rata-rata |y_kiri - y_kanan| sebelum vs sesudah (ORB matching)
"""

import os
import argparse
import numpy as np
import cv2

from utils import (CALIB_FILE, CALIB_LEFT_DIR, CALIB_RIGHT_DIR, load_calibration, Rectifier,
                   StereoSource, draw_horizontal_lines, stack_side_by_side, put_label, to_gray)


def parse_args():
    p = argparse.ArgumentParser(description="Demo rectification.")
    p.add_argument("--calib", default=CALIB_FILE)
    p.add_argument("--video", default=None, help="video stereo (side-by-side)")
    p.add_argument("--frame", type=int, default=60, help="nomor frame video yang dipakai")
    p.add_argument("--pair", type=int, default=0, help="indeks pasangan gambar kalibrasi (jika tanpa --video)")
    p.add_argument("--step", type=int, default=40, help="jarak antar garis hijau (px)")
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


def get_pair(args, swap):
    """Ambil sepasang gambar mentah (kiri, kanan) dari video atau folder kalibrasi."""
    if args.video:
        src = StereoSource(args.video, swap=swap)
        try:
            src.cap_l.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
            ok, left, right = src.read()
        finally:
            src.release()
        if not ok:
            raise RuntimeError(f"Gagal membaca frame {args.frame} dari video.")
        return left, right
    files = sorted(f for f in os.listdir(CALIB_LEFT_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))) \
        if os.path.isdir(CALIB_LEFT_DIR) else []
    if not files:
        raise FileNotFoundError("Tidak ada gambar kalibrasi. Berikan --video atau jalankan capture_calib.py.")
    name = files[min(args.pair, len(files) - 1)]
    left = cv2.imread(os.path.join(CALIB_LEFT_DIR, name))
    right = cv2.imread(os.path.join(CALIB_RIGHT_DIR, name))
    if left is None or right is None:
        raise FileNotFoundError(f"Gagal membaca pasangan {name}.")
    return (right, left) if swap else (left, right)


def vertical_error(left, right):
    """
    Cocokkan fitur ORB kiri-kanan, lalu hitung |y_kiri - y_kanan|.
    Pada gambar yang sudah rectified nilainya harus mendekati 0. Pasangan salah-cocok
    dibuang dengan ratio test dan 20% nilai terbesar dipangkas (mean terpangkas).
    """
    orb = cv2.ORB_create(nfeatures=4000)
    k1, d1 = orb.detectAndCompute(to_gray(left), None)
    k2, d2 = orb.detectAndCompute(to_gray(right), None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = matcher.knnMatch(d1, d2, k=2)
    dys = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            dys.append(abs(k1[m.queryIdx].pt[1] - k2[m.trainIdx].pt[1]))
    if len(dys) < 10:
        return None
    dys = np.sort(np.array(dys))
    trimmed = dys[: max(1, int(0.8 * len(dys)))]
    return {"n": len(dys), "median": float(np.median(dys)), "mean": float(trimmed.mean())}


def labeled(img, text):
    out = img.copy()
    put_label(out, text, (10, 30), (0, 255, 255), 0.9, 2)
    return out


def main():
    args = parse_args()
    calib = load_calibration(args.calib)
    swap = bool(int(calib.get("swap", 0)))
    left, right = get_pair(args, swap)

    rect = Rectifier(calib)
    left_r, right_r = rect.rectify(left, right)

    after = stack_side_by_side(draw_horizontal_lines(left_r, args.step), draw_horizontal_lines(right_r, args.step))
    before = stack_side_by_side(draw_horizontal_lines(left, args.step), draw_horizontal_lines(right, args.step))
    after = labeled(after, "SESUDAH rectification (kiri | kanan)")
    before = labeled(before, "SEBELUM rectification (kiri | kanan)")
    cv2.imwrite("rectified_proof.png", after)
    cv2.imwrite("before_rectification.png", before)

    eb = vertical_error(left, right)
    ea = vertical_error(left_r, right_r)
    print("\n=== Selisih baris |y_kiri - y_kanan| (piksel) ===")
    print(f"{'':12s}{'median':>10s}{'mean*':>10s}{'n cocok':>10s}")
    for label, e in (("SEBELUM", eb), ("SESUDAH", ea)):
        if e is None:
            print(f"{label:12s}  fitur terlalu sedikit untuk dicocokkan (coba frame lain / --video)")
        else:
            print(f"{label:12s}{e['median']:10.2f}{e['mean']:10.2f}{e['n']:10d}")
    print("(* mean terpangkas: 20% nilai terbesar dibuang agar tidak terpengaruh salah-cocok)")
    if ea and ea["median"] < 1.0:
        print("Rectification BAIK: titik yang sama berada di baris yang (hampir) sama.")
    elif ea:
        print("Rectification belum ideal (>1 px). Cek RMS kalibrasi / ulangi kalibrasi.")
    print("\nDisimpan: rectified_proof.png dan before_rectification.png")

    if not args.no_show:
        for title, img in (("Sebelum rectify", before), ("Sesudah rectify", after)):
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 1500, int(1500 * img.shape[0] / img.shape[1]))
            cv2.imshow(title, img)
        print("Tekan tombol apa saja pada jendela untuk menutup.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError, IOError, KeyError) as e:
        print(f"ERROR: {e}")
