"""
capture_calib.py - Ambil pasangan gambar chessboard untuk kalibrasi stereo.

Mode default AUTO: kamu cukup memegang papan dengan dua tangan, diam sebentar, dan program
menyimpan sendiri saat papan terdeteksi di kiri DAN kanan, diam, dan posisinya berbeda dari
gambar terakhir. Jadi tidak perlu menekan tombol sambil memegang papan.

Cara jalan:
    python capture_calib.py                  # auto, cari kamera sendiri
    python capture_calib.py --manual         # simpan hanya saat tekan SPASI
    python capture_calib.py --source 1       # paksa kamera indeks 1
    python capture_calib.py --video rekaman_chessboard.mp4

Tombol: SPASI = simpan (mode manual / paksa simpan), Q = selesai.

Saran pengambilan (penting untu k RMS error kecil):
  - Minimal 20 pasang valid, ideal 25-30.
  - Papan harus datar dan kaku (tempel di kardus tebal/akrilik).
  - Variasikan: posisi (kiri/tengah/kanan, atas/tengah/bawah, termasuk dekat tepi frame),
    jarak (dekat dan jauh), dan kemiringan (miring ke 4 arah, sekitar 20-40 derajat).
  - Jangan ubah fokus/zoom/posisi lensa setelah ini sampai video selesai direkam.
"""

import os
import re
import time
import argparse
import cv2
import numpy as np

from utils import (CHESSBOARD_INNER, CALIB_LEFT_DIR, CALIB_RIGHT_DIR, ensure_dir,
                   to_gray, find_chessboard, split_side_by_side, put_label)
from camera import open_camera

# =============================================================================
# KONFIGURASI
# =============================================================================
DEFAULT_WIDTH = 3840          # lebar frame side-by-side (2 x 1920)
DEFAULT_HEIGHT = 1080
DETECT_SCALE = 0.5            # deteksi di gambar setengah ukuran agar preview tidak lag
TARGET_PAIRS = 30             # target pasangan
MAX_PAIRS = 45                # berhenti menyimpan otomatis di jumlah ini
AUTO_INTERVAL_S = 2.0         # jeda minimal antar simpan otomatis
HOLD_STILL_S = 0.8            # papan harus diam selama ini sebelum disimpan (hindari blur)
STILL_PX = 4.0                # pergeseran sudut (px, resolusi penuh) yang masih dianggap diam
MIN_SHIFT_PX = 40.0           # beda minimal dengan gambar tersimpan terakhir (cegah duplikat)
PREVIEW_MAX_WIDTH = 1600

REQUIRED_TAGS = ["x:kiri", "x:tengah", "x:kanan", "y:atas", "y:tengah", "y:bawah",
                 "miring:atas", "miring:bawah", "miring:kiri", "miring:kanan"]
HINTS = {
    "x:kiri": "taruh papan di sisi KIRI frame",
    "x:tengah": "taruh papan di TENGAH frame",
    "x:kanan": "taruh papan di sisi KANAN frame",
    "y:atas": "taruh papan di bagian ATAS frame",
    "y:tengah": "taruh papan di tengah (vertikal)",
    "y:bawah": "taruh papan di bagian BAWAH frame",
    "miring:atas": "miringkan: sisi ATAS papan mendekat ke kamera",
    "miring:bawah": "miringkan: sisi BAWAH papan mendekat ke kamera",
    "miring:kiri": "miringkan: sisi KIRI papan mendekat ke kamera",
    "miring:kanan": "miringkan: sisi KANAN papan mendekat ke kamera",
    "ukuran": "variasikan jarak: dekatkan DAN jauhkan papan",
}


def next_index(folder):
    """Nomor berikutnya supaya gambar lama tidak tertimpa kalau program dijalankan ulang."""
    biggest = 0
    if os.path.isdir(folder):
        for f in os.listdir(folder):
            m = re.match(r"pair_(\d+)\.png$", f)
            if m:
                biggest = max(biggest, int(m.group(1)))
    return biggest + 1


def pose_tags(corners, eye_w, eye_h, pattern=CHESSBOARD_INNER):
    """
    Deskripsi pose papan (posisi & kemiringan) untuk memberi petunjuk variasi.
    Kemiringan diperkirakan dari rasio panjang sisi papan: sisi yang lebih dekat
    ke kamera tampak lebih panjang.
    """
    cols, rows = pattern
    c = corners.reshape(rows, cols, 2)
    center = c.reshape(-1, 2).mean(axis=0)
    tags = set()
    tags.add("x:kiri" if center[0] < eye_w / 3 else ("x:kanan" if center[0] > 2 * eye_w / 3 else "x:tengah"))
    tags.add("y:atas" if center[1] < eye_h / 3 else ("y:bawah" if center[1] > 2 * eye_h / 3 else "y:tengah"))

    top = np.linalg.norm(c[0, 0] - c[0, -1])
    bottom = np.linalg.norm(c[-1, 0] - c[-1, -1])
    left = np.linalg.norm(c[0, 0] - c[-1, 0])
    right = np.linalg.norm(c[0, -1] - c[-1, -1])
    if bottom > 0 and top / bottom > 1.08:
        tags.add("miring:atas")
    elif top > 0 and bottom / top > 1.08:
        tags.add("miring:bawah")
    if right > 0 and left / right > 1.08:
        tags.add("miring:kiri")
    elif left > 0 and right / left > 1.08:
        tags.add("miring:kanan")
    size = np.linalg.norm(c[0, 0] - c[0, -1]) / eye_w
    return tags, size


def mean_shift(a, b):
    """Rata-rata pergeseran dua set sudut (px)."""
    return float(np.mean(np.linalg.norm(a.reshape(-1, 2) - b.reshape(-1, 2), axis=1)))


def parse_args():
    p = argparse.ArgumentParser(description="Ambil gambar kalibrasi stereo.")
    p.add_argument("--source", default="auto", help="auto | indeks kamera | path video")
    p.add_argument("--video", default=None, help="path video (sama dengan --source path)")
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p.add_argument("--manual", action="store_true", help="matikan auto-capture")
    p.add_argument("--interval", type=float, default=AUTO_INTERVAL_S)
    p.add_argument("--min-shift", type=float, default=MIN_SHIFT_PX)
    p.add_argument("--left-dir", default=CALIB_LEFT_DIR)
    p.add_argument("--right-dir", default=CALIB_RIGHT_DIR)
    return p.parse_args()


def main():
    args = parse_args()
    source = args.video if args.video else args.source
    cap, label, (W, H) = open_camera(source, args.width, args.height)
    is_file = not (str(source).lower() == "auto" or str(source).isdigit())
    eye_w, eye_h = W // 2, H
    print(f"\nSumber: {label} | frame {W}x{H} -> per kamera {eye_w}x{eye_h}")
    if W < 1.8 * H:
        print("PERINGATAN: frame tidak terlihat side-by-side. Cek kamera/resolusi.")

    ensure_dir(args.left_dir)
    ensure_dir(args.right_dir)
    idx = next_index(args.left_dir)
    saved = idx - 1  # jumlah file yang sudah ada
    covered, sizes = set(), []
    last_corners = None      # sudut kiri pada gambar yang terakhir disimpan
    prev_corners = None      # sudut kiri pada frame sebelumnya (untuk deteksi diam)
    still_since = None
    last_save_t = 0.0
    msg, msg_until = "", 0.0
    auto = not args.manual
    delay = int(1000 / max(cap.get(cv2.CAP_PROP_FPS) or 30, 1)) if is_file else 1

    cv2.namedWindow("Capture kalibrasi", cv2.WINDOW_NORMAL)
    print("Mode:", "AUTO (tekan Q untuk selesai)" if auto else "MANUAL (SPASI = simpan, Q = selesai)")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("Sumber video habis / gagal membaca frame.")
            break
        left, right = split_side_by_side(frame)
        now = time.time()

        # Deteksi di resolusi kecil: jauh lebih cepat, dan cukup untuk menilai "terdeteksi/tidak"
        sl = cv2.resize(to_gray(left), None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
        sr = cv2.resize(to_gray(right), None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
        okL, cL = find_chessboard(sl, fast=True, refine=False)
        okR, cR = find_chessboard(sr, fast=True, refine=False)
        both = okL and okR

        cur = (cL / DETECT_SCALE) if okL else None   # koordinat resolusi penuh (perkiraan)

        # --- deteksi papan diam ---
        if both and prev_corners is not None and mean_shift(cur, prev_corners) < STILL_PX:
            if still_since is None:
                still_since = now
        else:
            still_since = None
        prev_corners = cur if both else None
        still_ok = still_since is not None and (now - still_since) >= HOLD_STILL_S

        different = True if last_corners is None or cur is None else mean_shift(cur, last_corners) >= args.min_shift

        # --- keputusan simpan ---
        want_save = False
        if auto and both and still_ok and different and (now - last_save_t) >= args.interval and (saved < MAX_PAIRS + idx - 1):
            want_save = True

        key = cv2.waitKey(delay) & 0xFF
        if key == ord("q"):
            break
        if key == 32:  # spasi
            if not both:
                msg, msg_until = "TIDAK DISIMPAN: papan belum terdeteksi di kiri+kanan", now + 2
            elif not different and last_corners is not None:
                msg, msg_until = "TIDAK DISIMPAN: pose mirip gambar sebelumnya, ubah posisi/sudut", now + 2
            else:
                want_save = True

        if want_save:
            # Verifikasi di resolusi penuh (lebih ketat) sebelum menyimpan
            gl, gr = to_gray(left), to_gray(right)
            fL, fcL = find_chessboard(gl, fast=False, refine=True)
            fR, fcR = find_chessboard(gr, fast=False, refine=True)
            if fL and fR:
                name = f"pair_{idx:04d}.png"
                cv2.imwrite(os.path.join(args.left_dir, name), left)
                cv2.imwrite(os.path.join(args.right_dir, name), right)
                tags, size = pose_tags(fcL, eye_w, eye_h)
                covered |= tags
                sizes.append(size)
                last_corners = fcL
                idx += 1
                saved += 1
                last_save_t = time.time()
                msg, msg_until = f"TERSIMPAN {name}", time.time() + 1.5
                print(f"  tersimpan {name}  (total {saved})")
            else:
                msg, msg_until = "gagal verifikasi resolusi penuh (blur/silau?), coba lagi", time.time() + 2

        # --- tampilan ---
        vl = cv2.resize(left, None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
        vr = cv2.resize(right, None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
        cv2.drawChessboardCorners(vl, CHESSBOARD_INNER, cL, okL)
        cv2.drawChessboardCorners(vr, CHESSBOARD_INNER, cR, okR)
        vis = np.hstack([vl, vr])
        if vis.shape[1] > PREVIEW_MAX_WIDTH:
            s = PREVIEW_MAX_WIDTH / vis.shape[1]
            vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

        if both:
            status, col = ("TERDETEKSI KIRI+KANAN" + (" | DIAM" if still_ok else " | tahan diam..."), (0, 255, 0))
        else:
            status, col = (f"TIDAK VALID (kiri={'ya' if okL else 'tidak'}, kanan={'ya' if okR else 'tidak'})", (0, 0, 255))
        put_label(vis, status, (10, 28), col, 0.7, 2)
        put_label(vis, f"Tersimpan: {saved}/{TARGET_PAIRS}   mode: {'AUTO' if auto else 'MANUAL'}", (10, 60), (255, 255, 255), 0.6)

        missing = [t for t in REQUIRED_TAGS if t not in covered]
        if len(sizes) >= 2 and max(sizes) / max(min(sizes), 1e-6) < 1.8:
            missing.append("ukuran")
        if len(sizes) < 2:
            missing.append("ukuran")
        if saved >= TARGET_PAIRS and not missing:
            put_label(vis, "VARIASI CUKUP - tekan Q untuk selesai", (10, 92), (0, 255, 0), 0.6)
        else:
            for i, t in enumerate(missing[:3]):
                put_label(vis, f"Saran: {HINTS[t]}", (10, 92 + 28 * i), (0, 200, 255), 0.55)
        if time.time() < msg_until:
            put_label(vis, msg, (10, vis.shape[0] - 14), (0, 255, 255), 0.6)

        cv2.imshow("Capture kalibrasi", vis)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSelesai. Total pasangan di folder: {saved}")
    if saved < 20:
        print("PERINGATAN: kurang dari 20 pasang. Tambah lagi untuk hasil kalibrasi yang baik.")
    print("Lanjut: python calibrate.py")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, IOError, RuntimeError, ValueError) as e:
        print(f"ERROR: {e}")
