"""
calibrate.py - Kalibrasi kamera kiri, kanan, lalu stereo + stereoRectify.

Cara jalan:
    python calibrate.py
    python calibrate.py --left-dir calib_images/left --right-dir calib_images/right --out calib.npz
    python calibrate.py --alpha 1.0        # pertahankan seluruh FOV (ada tepi hitam)

Alur:
  1. Deteksi sudut chessboard pada semua pasangan (resolusi penuh + cornerSubPix).
     Hanya pasangan yang terdeteksi di KIRI dan KANAN yang dipakai.
  2. calibrateCamera untuk tiap kamera -> K, distorsi, RMS reprojection error.
     Pasangan dengan error per-gambar tinggi dibuang otomatis (biasanya gambar blur).
  3. stereoCalibrate dengan CALIB_FIX_INTRINSIC -> R, T, E, F.
     Alasan FIX_INTRINSIC: intrinsik sudah dikalibrasi tiap kamera dengan banyak data;
     membiarkan stereoCalibrate mengubahnya bersamaan dengan R,T menambah jumlah
     parameter dan sering membuat hasil malah kurang stabil kalau data hanya 20-30 pasang.
  4. stereoRectify -> R1, R2, P1, P2, Q. Simpan ke calib.npz.

Target kualitas: RMS < 0.5 px bagus; 0.5-1.0 px masih bisa dipakai; > 1.0 px ulangi capture.
Kalau sisi kiri/kanan tertukar (T[0] > 0) program otomatis menukar dan mencatat swap=1.
"""

import os
import glob
import argparse
import numpy as np
import cv2

from utils import (CHESSBOARD_INNER, SQUARE_SIZE_MM, CALIB_LEFT_DIR, CALIB_RIGHT_DIR,
                   CALIB_FILE, make_object_points, find_chessboard, to_gray, save_calibration)


def parse_args():
    p = argparse.ArgumentParser(description="Kalibrasi stereo camera.")
    p.add_argument("--left-dir", default=CALIB_LEFT_DIR)
    p.add_argument("--right-dir", default=CALIB_RIGHT_DIR)
    p.add_argument("--out", default=CALIB_FILE)
    p.add_argument("--alpha", type=float, default=0.0,
                   help="0 = crop area tak valid (zoom sedikit), 1 = pertahankan semua piksel")
    p.add_argument("--max-view-error", type=float, default=1.0,
                   help="buang pasangan dengan RMS per-gambar di atas nilai ini (px)")
    p.add_argument("--min-pairs", type=int, default=10)
    p.add_argument("--full-distortion", action="store_true",
                   help="izinkan k3 bebas (untuk lensa sangat lebar; butuh data lebih banyak)")
    return p.parse_args()


def list_images(folder):
    files = {}
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        for f in glob.glob(os.path.join(folder, ext)):
            files[os.path.basename(f)] = f
    return files


def collect_pairs(left_dir, right_dir):
    """Deteksi chessboard pada semua pasangan; kembalikan yang valid di kedua sisi."""
    L, R = list_images(left_dir), list_images(right_dir)
    if not L or not R:
        raise FileNotFoundError(
            f"Gambar tidak ditemukan di '{left_dir}' / '{right_dir}'. Jalankan capture_calib.py dulu.")
    names = sorted(set(L) & set(R))
    if not names:
        raise FileNotFoundError("Tidak ada nama file yang sama antara folder kiri dan kanan.")
    if len(names) != len(L) or len(names) != len(R):
        print(f"PERINGATAN: jumlah file kiri={len(L)}, kanan={len(R)}; dipakai yang berpasangan: {len(names)}")

    valid, size = [], None
    for name in names:
        imL, imR = cv2.imread(L[name]), cv2.imread(R[name])
        if imL is None or imR is None:
            print(f"  {name}: DIBUANG (file gagal dibaca)")
            continue
        if imL.shape != imR.shape:
            print(f"  {name}: DIBUANG (ukuran kiri dan kanan berbeda)")
            continue
        cur = (imL.shape[1], imL.shape[0])
        if size is None:
            size = cur
        elif cur != size:
            print(f"  {name}: DIBUANG (ukuran {cur} beda dari {size})")
            continue
        okL, cL = find_chessboard(to_gray(imL), fast=False, refine=True)
        okR, cR = find_chessboard(to_gray(imR), fast=False, refine=True)
        if okL and okR:
            valid.append((name, cL, cR))
            print(f"  {name}: OK")
        else:
            why = "kiri" if not okL and okR else ("kanan" if okL and not okR else "kiri+kanan")
            print(f"  {name}: DIBUANG (chessboard tidak terdeteksi di {why})")
    return valid, size, len(names)


def view_errors(objp, pts_list, K, D, rvecs, tvecs):
    """RMS reprojection error per gambar (px)."""
    errs = []
    for pts, rv, tv in zip(pts_list, rvecs, tvecs):
        proj, _ = cv2.projectPoints(objp, rv, tv, K, D)
        diff = pts.reshape(-1, 2).astype(np.float64) - proj.reshape(-1, 2).astype(np.float64)
        errs.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
    return errs


# Mengunci k3 (koefisien distorsi orde-6): dengan hanya 20-30 gambar, k3 sering overfit
# (nilai liar) dan membuat hasil rectify ter-zoom/melengkung di tepi. Untuk lensa biasa
# (bukan fisheye) k1,k2,p1,p2 sudah cukup. Pakai --full-distortion jika lensa sangat lebar.
CALIB_FLAGS = cv2.CALIB_FIX_K3


def calibrate_single(objp, pts_list, size):
    obj = [objp] * len(pts_list)
    rms, K, D, rv, tv = cv2.calibrateCamera(obj, pts_list, size, None, None, flags=CALIB_FLAGS)
    return rms, K, D, view_errors(objp, pts_list, K, D, rv, tv)


def run_calibration(objp, valid, ptsL, ptsR, size, min_pairs, max_view_error, alpha):
    """Satu putaran kalibrasi lengkap untuk peran kiri=ptsL, kanan=ptsR."""
    names = [v[0] for v in valid]
    idx = list(range(len(names)))

    for attempt in range(2):
        L = [ptsL[i] for i in idx]
        R_ = [ptsR[i] for i in idx]
        rmsL, K1, D1, eL = calibrate_single(objp, L, size)
        rmsR, K2, D2, eR = calibrate_single(objp, R_, size)
        scored = sorted(((max(a, b), i) for i, a, b in zip(idx, eL, eR) if max(a, b) > max_view_error),
                        reverse=True)
        # Buang paling banyak 30% pasangan (yang terburuk) supaya data tidak habis oleh ambang ketat
        bad = [i for _, i in scored[: max(1, int(0.3 * len(idx)))]]
        if attempt == 0 and bad and (len(idx) - len(bad)) >= min_pairs:
            print(f"\nMembuang {len(bad)} pasangan dengan error per-gambar > {max_view_error} px:")
            for i in bad:
                print(f"   - {names[i]}")
            idx = [i for i in idx if i not in bad]
            continue
        if attempt == 0 and bad:
            print(f"\nCatatan: {len(bad)} pasangan errornya tinggi tapi tidak dibuang "
                  f"(sisa akan < {min_pairs} pasang).")
        break

    print(f"\nPasangan dipakai: {len(idx)}")
    print("\n=== Kamera KIRI ===")
    print("Camera matrix:\n", np.round(K1, 3))
    print("Distorsi:", np.round(D1.ravel(), 5))
    print(f"RMS reprojection error: {rmsL:.4f} px")
    print("\n=== Kamera KANAN ===")
    print("Camera matrix:\n", np.round(K2, 3))
    print("Distorsi:", np.round(D2.ravel(), 5))
    print(f"RMS reprojection error: {rmsR:.4f} px")

    obj = [objp] * len(L)
    crit = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-6)
    rms_st, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj, L, R_, K1.copy(), D1.copy(), K2.copy(), D2.copy(), size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)

    # Bukti kuantitatif: setelah rectify, sudut yang sama harus berada di baris yang sama
    vert = []
    for cl, cr in zip(L, R_):
        ul = cv2.undistortPoints(cl, K1, D1, R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(cr, K2, D2, R=R2, P=P2).reshape(-1, 2)
        vert.append(np.abs(ul[:, 1] - ur[:, 1]))
    vert = np.concatenate(vert)

    return dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F, R1=R1, R2=R2, P1=P1, P2=P2,
                Q=Q, roi1=np.array(roi1), roi2=np.array(roi2), rms_left=rmsL, rms_right=rmsR,
                rms_stereo=rms_st, n_pairs=len(idx), vert_mean=float(vert.mean()),
                vert_max=float(vert.max()))


def main():
    global CALIB_FLAGS
    args = parse_args()
    if args.full_distortion:
        CALIB_FLAGS = 0
    print(f"Chessboard {CHESSBOARD_INNER[0]}x{CHESSBOARD_INNER[1]} inner corners, kotak {SQUARE_SIZE_MM} mm\n")
    print("Mendeteksi chessboard (resolusi penuh, bisa agak lama)...")
    valid, size, total = collect_pairs(args.left_dir, args.right_dir)
    print(f"\nPasangan valid: {len(valid)} dari {total} (dibuang: {total - len(valid)})")
    if len(valid) < args.min_pairs:
        raise RuntimeError(f"Pasangan valid hanya {len(valid)} (< {args.min_pairs}). "
                           "Ambil lebih banyak gambar dengan capture_calib.py.")
    print(f"Ukuran gambar per kamera: {size[0]}x{size[1]}")

    objp = make_object_points()
    ptsL = [v[1] for v in valid]
    ptsR = [v[2] for v in valid]

    swap = 0
    res = run_calibration(objp, valid, ptsL, ptsR, size, args.min_pairs, args.max_view_error, args.alpha)

    # Konvensi OpenCV: kamera kanan berada di sisi +X kamera kiri -> T[0] negatif.
    if float(res["T"].ravel()[0]) > 0:
        print("\n!!! T[0] > 0: sisi kiri/kanan terdeteksi TERTUKAR. Mengulang dengan menukar peran...")
        swap = 1
        res = run_calibration(objp, valid, ptsR, ptsL, size, args.min_pairs, args.max_view_error, args.alpha)

    T = res["T"].ravel()
    baseline = float(np.linalg.norm(T))
    f_rect = float(res["P1"][0, 0])

    print("\n=== STEREO ===")
    print("R (rotasi kanan terhadap kiri):\n", np.round(res["R"], 5))
    print("T (mm):", np.round(T, 3))
    print(f"RMS stereo: {res['rms_stereo']:.4f} px")
    print(f"BASELINE (norm T): {baseline:.2f} mm = {baseline / 10:.2f} cm")
    print(f"Fokus setelah rectify: {f_rect:.1f} px (fokus asli kiri {res['K1'][0, 0]:.1f} px)")
    if f_rect > 1.3 * float(res["K1"][0, 0]):
        print("PERINGATAN: rectify memperbesar gambar >30% (sebagian bidang pandang terpotong). "
              "Coba --alpha 1.0, atau periksa kualitas kalibrasi.")
    print(f"Selisih baris sudut setelah rectify: rata-rata {res['vert_mean']:.3f} px, maks {res['vert_max']:.3f} px")
    print(f"Swap kiri/kanan: {'YA (otomatis diterapkan di script lain)' if swap else 'tidak'}")

    # Penilaian kualitas
    worst = max(res["rms_left"], res["rms_right"], res["rms_stereo"])
    print("\n=== PENILAIAN ===")
    if worst < 0.5:
        print("BAGUS: semua RMS < 0.5 px.")
    elif worst < 1.0:
        print("CUKUP: RMS antara 0.5-1.0 px. Bisa dipakai; tambah variasi pose kalau mau lebih baik.")
    else:
        print("KURANG: RMS > 1.0 px. Ulangi capture (papan harus datar, gambar tajam, variasi pose lebih banyak).")
    if res["n_pairs"] < 20:
        print(f"Catatan: hanya {res['n_pairs']} pasang dipakai (disarankan >= 20).")
    if not (30.0 <= baseline <= 250.0):
        print("Catatan: baseline di luar kisaran umum (3-25 cm). Cek SQUARE_SIZE_MM di utils.py "
              "(ukur satu kotak dengan penggaris).")

    save_calibration(args.out, K1=res["K1"], D1=res["D1"], K2=res["K2"], D2=res["D2"],
                     R=res["R"], T=res["T"], E=res["E"], F=res["F"], R1=res["R1"], R2=res["R2"],
                     P1=res["P1"], P2=res["P2"], Q=res["Q"], roi1=res["roi1"], roi2=res["roi2"],
                     image_size=np.array(size), rms_left=res["rms_left"], rms_right=res["rms_right"],
                     rms_stereo=res["rms_stereo"], baseline_mm=baseline, swap=np.array(swap))
    print(f"\nKalibrasi disimpan ke {args.out}")
    print("Lanjut: python rectify_demo.py")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, cv2.error) as e:
        print(f"ERROR: {e}")
