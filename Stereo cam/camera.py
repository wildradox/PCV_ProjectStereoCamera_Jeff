"""
camera.py - Buka kamera stereo.

Default ("auto"): dua kamera USB terpisah (indeks 1 dan 2) digabung jadi satu frame
side-by-side. Kalau gagal, coba cari satu kamera stereo yang sudah side-by-side.

Sumber yang didukung oleh open_camera():
    "auto"        -> dual kamera DUAL_INDICES, fallback cari kamera side-by-side
    "1,2"         -> dual kamera indeks 1 dan 2 (bebas, mis. "2,1" untuk tukar)
    "1"           -> satu kamera yang sudah side-by-side
    "video.mp4"   -> file video
"""

import sys
import cv2
import numpy as np

DUAL_INDICES = (1, 2)       # (kiri, kanan). Kalau tertukar, calibrate.py otomatis menanganinya.
EYE_W, EYE_H = 1920, 1080   # resolusi tiap kamera
FPS = 30


def _backends():
    if sys.platform.startswith("win"):
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    if sys.platform.startswith("linux"):
        return [cv2.CAP_V4L2, cv2.CAP_ANY]
    return [cv2.CAP_ANY]
def _open_one(index, w, h, fps=FPS):
    """Buka satu kamera dengan MJPG + resolusi diminta. Return cap atau None."""
    for be in _backends():
        cap = cv2.VideoCapture(index, be)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # sebelum set ukuran
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # fokus HARUS tetap, kalau tidak kalibrasi rusak
        ok = False
        for _ in range(30):                  # warm-up
            ok, f = cap.read()
        if ok and f is not None:
            return cap
        cap.release()
    return None

class DualCamera:
    """Dua kamera terpisah digabung menjadi satu frame side-by-side (kiri | kanan)."""
    def __init__(self, cap_l, cap_r):
        self.cap_l, self.cap_r = cap_l, cap_r

    def isOpened(self):
        return self.cap_l.isOpened() and self.cap_r.isOpened()

    def read(self):
        # grab keduanya dulu supaya selisih waktu sekecil mungkin, baru decode
        if not (self.cap_l.grab() and self.cap_r.grab()):
            return False, None
        ok1, a = self.cap_l.retrieve()
        ok2, b = self.cap_r.retrieve()
        if not (ok1 and ok2):
            return False, None
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]))
        return True, np.hstack([a, b])

    def get(self, prop):
        v = self.cap_l.get(prop)
        return 2 * v if prop == cv2.CAP_PROP_FRAME_WIDTH else v

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            value = value // 2
        return self.cap_l.set(prop, value) and self.cap_r.set(prop, value)

    def release(self):
        self.cap_l.release()
        self.cap_r.release()


def open_dual(i, j, eye_w=EYE_W, eye_h=EYE_H, fps=FPS):
    cl = _open_one(i, eye_w, eye_h, fps)
    if cl is None:
        raise IOError(f"Kamera indeks {i} tidak bisa dibuka (tutup Zoom/OBS/Camera app).")
    cr = _open_one(j, eye_w, eye_h, fps)
    if cr is None:
        cl.release()
        raise IOError(f"Kamera indeks {j} tidak bisa dibuka (tutup Zoom/OBS/Camera app).")
    cam = DualCamera(cl, cr)
    ok, frame = cam.read()
    if not ok:
        cam.release()
        raise IOError("Gagal membaca frame dari dua kamera.")
    h, w2 = frame.shape[:2]
    if (w2 // 2, h) != (eye_w, eye_h):
        print(f"PERINGATAN: resolusi per kamera {w2 // 2}x{h}, bukan {eye_w}x{eye_h}. "
              "Pakai resolusi yang sama untuk kalibrasi DAN rekam video.")
    return cam, f"DUAL kamera {i}+{j}", (w2, h)


def _open_single(index, width, height, fps=FPS):
    cap = _open_one(index, width, height, fps)
    if cap is None:
        return None
    ok, f = cap.read()
    if not ok:
        cap.release()
        return None
    h, w = f.shape[:2]
    return cap, f"kamera {index}", (w, h)


def open_camera(source="auto", width=3840, height=1080, fps=FPS):
    """Return (cap, label, (W, H)) dengan W = lebar frame side-by-side."""
    src = str(source).strip()
    eye_w, eye_h = width // 2, height

    if src.lower() == "auto":
        try:
            return open_dual(*DUAL_INDICES, eye_w, eye_h, fps)
        except IOError as e:
            print(f"Dual kamera gagal ({e}). Mencari kamera side-by-side...")
        for idx in range(4):
            r = _open_single(idx, width, height, fps)
            if r and r[2][0] >= 1.8 * r[2][1]:
                return r
            if r:
                r[0].release()
        raise IOError("Tidak ada kamera stereo ditemukan.")

    if "," in src:
        i, j = [int(x) for x in src.split(",")]
        return open_dual(i, j, eye_w, eye_h, fps)

    if src.isdigit():
        r = _open_single(int(src), width, height, fps)
        if r is None:
            raise IOError(f"Kamera indeks {src} tidak bisa dibuka.")
        return r

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError(f"File video tidak bisa dibuka: {src}")
    return cap, f"video {src}", (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                 int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))