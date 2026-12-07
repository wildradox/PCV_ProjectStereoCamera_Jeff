"""
record_video.py - Rekam video stereo (side-by-side) untuk diukur oleh measure.py.

Dibuat supaya kamu bisa merekam di sesi kamera yang sama dengan kalibrasi (antrean kamera
terbatas). Ada hitung mundur agar sempat berdiri dan memegang objek.

Cara jalan:
    python record_video.py                       # 5 dtk hitung mundur, rekam 15 dtk
    python record_video.py --duration 20 --countdown 8 --out video_stereo.mp4
    python record_video.py --source 1

Tombol: Q = hentikan rekaman lebih awal.

Tips rekam:
  - Berdiri tegak, seluruh tubuh (kepala sampai kaki) masuk frame, jarak sekitar 1.5-2.5 m.
  - Berdiri di tengah frame, background polos dan minimal 1 m di belakangmu.
  - Pegang objek di depan dada, sisi terpanjangnya menghadap kamera, jangan tertutup tangan.
  - Pakai pakaian/objek yang bertekstur (bukan polos total) agar disparity terhitung.
  - Jangan ubah fokus/zoom/posisi kamera sejak kalibrasi.
"""

import os
import time
import argparse
import cv2

from utils import CALIB_FILE, put_label
from camera import open_camera

DEFAULT_WIDTH = 3840
DEFAULT_HEIGHT = 1080
PREVIEW_MAX_WIDTH = 1500


def parse_args():
    p = argparse.ArgumentParser(description="Rekam video stereo side-by-side.")
    p.add_argument("--source", default="auto")
    p.add_argument("--out", default="video_stereo.mp4")
    p.add_argument("--duration", type=float, default=15.0, help="lama rekam (detik)")
    p.add_argument("--countdown", type=float, default=5.0, help="hitung mundur (detik)")
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--calib", default=CALIB_FILE)
    p.add_argument("--write-fps", type=float, default=10.0, help="fps yang ditulis ke file")
    return p.parse_args()


def show(frame, lines):
    vis = frame
    if vis.shape[1] > PREVIEW_MAX_WIDTH:
        s = PREVIEW_MAX_WIDTH / vis.shape[1]
        vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    else:
        vis = vis.copy()
    for i, (txt, col) in enumerate(lines):
        put_label(vis, txt, (10, 34 + 34 * i), col, 0.9, 2)
    cv2.imshow("Rekam video stereo", vis)


def main():
    args = parse_args()
    cap, label, (W, H) = open_camera(args.source, args.width, args.height, args.fps)
    print(f"Sumber: {label} | frame {W}x{H} -> per kamera {W // 2}x{H}")

    # Resolusi video HARUS sama dengan resolusi kalibrasi, kalau tidak rectification menolak
    if os.path.isfile(args.calib):
        import numpy as np
        size = tuple(int(v) for v in np.load(args.calib)["image_size"])
        if size != (W // 2, H):
            print(f"PERINGATAN: kalibrasi dibuat di {size[0]}x{size[1]} per kamera, "
                  f"tapi sekarang {W // 2}x{H}. Hasil tidak bisa dipakai tanpa kalibrasi ulang.")

    cv2.namedWindow("Rekam video stereo", cv2.WINDOW_NORMAL)

    # --- hitung mundur sambil mengukur fps asli kamera ---
    # fps asli penting: kalau fps file video salah, video terputar terlalu cepat/lambat.
    t0 = time.time()
    n_cd, t_meas = 0, None
    frame = None
    while time.time() - t0 < args.countdown:
        ok, f = cap.read()
        if not ok:
            raise RuntimeError("Gagal membaca frame dari kamera.")
        frame = f
        remaining = args.countdown - (time.time() - t0)
        if remaining < 3 and t_meas is None:
            t_meas, n_cd = time.time(), 0
        if t_meas is not None:
            n_cd += 1
        show(frame, [(f"Bersiap... {remaining:.0f}", (0, 255, 255))])
        if cv2.waitKey(1) & 0xFF == ord("q"):
            cap.release(); cv2.destroyAllWindows(); return
    fps_est = n_cd / max(time.time() - t_meas, 1e-3) if t_meas and n_cd > 5 else args.fps
    fps_est = min(max(fps_est, 5.0), 60.0)
    print(f"Perkiraan fps kamera: {fps_est:.1f}")

    h, w = frame.shape[:2]
    
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.write_fps, (w, h))
    if not writer.isOpened():
        raise IOError(f"Gagal membuat file video: {args.out}")

    print("REKAM...")
    t_start = time.time()
    n = 0
    while time.time() - t_start < args.duration:
        ok, f = cap.read()
        if not ok:
            print("Frame gagal dibaca, rekaman dihentikan.")
            break
        writer.write(f)
        n += 1
        left = args.duration - (time.time() - t_start)
        show(f, [(f"REC  sisa {left:.0f} dtk   frame {n}", (0, 0, 255))])
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    dur = time.time() - t_start
    print(f"Selesai: {n} frame dalam {dur:.1f} dtk ({n / max(dur, 1e-3):.1f} fps) -> {args.out}")
    print(f"Lanjut: python measure.py --video {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, IOError, RuntimeError) as e:
        print(f"ERROR: {e}")
