"""
camera.py - Membuka stereo camera (side-by-side) secara otomatis.

Dipakai oleh capture_calib.py dan record_video.py.

Kenapa dibuat otomatis: indeks kamera berbeda-beda tiap laptop (webcam bawaan biasanya 0,
stereo camera sering 1 atau 2), dan webcam sering membuka resolusi kecil kalau tidak
diminta. Modul ini mencoba beberapa indeks/backend dan memilih yang benar-benar
mengeluarkan frame side-by-side.
"""

import os
import sys
import cv2

from utils import SBS_MIN_RATIO


def _backends():
    """Daftar backend yang dicoba, berurutan. DSHOW dulu di Windows (paling cepat & stabil)."""
    if sys.platform.startswith("win"):
        return [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]
    if sys.platform.startswith("linux"):
        return [("V4L2", cv2.CAP_V4L2), ("ANY", cv2.CAP_ANY)]
    return [("ANY", cv2.CAP_ANY)]


def _try_open(index, backend, width, height, fps):
    """Buka satu kamera, minta resolusi/MJPG, baca beberapa frame pemanasan."""
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None, None
    # MJPG wajib untuk resolusi besar: format mentah (YUY2) di USB sering
    # dibatasi ke fps sangat rendah pada 3840x1080.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    frame = None
    # Beberapa frame pertama sering hitam/kosong; buang agar exposure stabil
    for _ in range(8):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
    if frame is None:
        cap.release()
        return None, None
    return cap, frame


def open_camera(source="auto", width=3840, height=1080, fps=30, verbose=True):
    """
    Buka sumber stereo.
      source = "auto"      : cari kamera side-by-side di indeks 0-4
      source = "1" / 1     : pakai indeks kamera tertentu
      source = "video.mp4" : pakai file video

    Mengembalikan (cap, label, (lebar_frame, tinggi_frame)).
    """
    src = str(source).strip()

    # --- file video ---
    if src.lower() != "auto" and not src.isdigit():
        if not os.path.isfile(src):
            raise FileNotFoundError(f"File video tidak ditemukan: {src}")
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise IOError(f"Gagal membuka video: {src}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return cap, src, (w, h)

    explicit = src.isdigit()
    indices = [int(src)] if explicit else list(range(0, 5))
    best = None  # kandidat stereo tapi resolusi tidak persis seperti yang diminta

    if verbose:
        print(f"Mencari kamera (target {width}x{height})...")

    for bname, bid in _backends():
        for idx in indices:
            cap, frame = _try_open(idx, bid, width, height, fps)
            if cap is None:
                continue
            h, w = frame.shape[:2]
            label = f"indeks {idx} ({bname})"
            if verbose:
                print(f"  kamera {label}: {w}x{h}")
            stereo_ok = w >= SBS_MIN_RATIO * h
            exact = (w == width and h == height)

            if explicit or (stereo_ok and exact):
                if best is not None:
                    best[1].release()
                if verbose and not exact:
                    print(f"  PERINGATAN: resolusi {w}x{h}, bukan {width}x{height}.")
                return cap, label, (w, h)

            if stereo_ok and (best is None or w > best[0]):
                if best is not None:
                    best[1].release()
                best = (w, cap, label, (w, h))
            else:
                cap.release()

    if best is not None:
        w, cap, label, size = best
        if verbose:
            print(f"  PERINGATAN: resolusi tertinggi yang tersedia {size[0]}x{size[1]} "
                  f"(diminta {width}x{height}). Dipakai: kamera {label}.")
        return cap, label, size

    raise RuntimeError(
        "Kamera stereo tidak ditemukan. Cek: (1) kabel USB tercolok, (2) tidak sedang "
        "dipakai aplikasi lain (Zoom/Camera/OBS), (3) coba --source 0, 1, atau 2 secara "
        "manual, (4) tutup program Python lain yang membuka kamera."
    )
