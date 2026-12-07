"""
utils.py - Fungsi bantu bersama untuk proyek Pengukuran dengan Stereo Camera.

Dipakai oleh: capture_calib.py, calibrate.py, rectify_demo.py, measure.py, evaluate.py
Library: hanya OpenCV (cv2), NumPy, dan modul bawaan Python.

Cara cek cepat file ini:
    python utils.py
"""

import os
import cv2
import numpy as np

# =============================================================================
# KONFIGURASI (ubah di sini, semua script lain ikut berubah)
# =============================================================================
# Papan catur 10x7 kotak -> yang dihitung OpenCV adalah INNER CORNERS (titik
# pertemuan kotak), yaitu (kolom-1) x (baris-1) = 9 x 6.
CHESSBOARD_INNER = (9, 6)

# Ukuran sisi satu kotak dalam MILIMETER. Semua hasil kalibrasi (T, Q) otomatis
# berada dalam mm karena object points dibuat dalam mm. Konversi ke cm dilakukan
# di akhir (MM_TO_CM) supaya tidak ada campur satuan di tengah perhitungan.
SQUARE_SIZE_MM = 25.0
MM_TO_CM = 0.1

# Mode format stereo:
#   "auto"         : jika lebar >= 1.8 x tinggi dianggap side-by-side (kiri|kanan
#                    digabung dalam satu frame), selain itu error.
#   "side_by_side" : paksa belah dua frame.
#   "separate"     : kiri dan kanan dari dua sumber terpisah (dua file/kamera).
STEREO_MODE = "auto"

# Rasio lebar/tinggi minimum agar frame dianggap side-by-side pada mode "auto".
SBS_MIN_RATIO = 1.8

# Folder & file default
CALIB_IMAGE_DIR = "calib_images"
CALIB_LEFT_DIR = os.path.join(CALIB_IMAGE_DIR, "left")
CALIB_RIGHT_DIR = os.path.join(CALIB_IMAGE_DIR, "right")
CALIB_FILE = "calib.npz"

# Batas jarak yang dianggap wajar. Di resolusi rendah, error kedalaman tumbuh
# kira-kira sebanding dengan Z^2, jadi di atas ini hasilnya mulai tidak andal.
MAX_RELIABLE_DISTANCE_CM = 300.0


# =============================================================================
# FILE & FOLDER
# =============================================================================
def ensure_dir(path):
    """Buat folder jika belum ada (aman dipanggil berulang)."""
    os.makedirs(path, exist_ok=True)
    return path


# =============================================================================
# SUMBER VIDEO STEREO
# =============================================================================
def _parse_source(src):
    """
    Angka (mis. "0" atau 0) berarti indeks kamera; selain itu dianggap path file.
    Dibuat begini supaya argparse (yang selalu memberi string) bisa langsung dipakai.
    """
    if isinstance(src, int):
        return src
    if isinstance(src, str) and src.strip().isdigit():
        return int(src.strip())
    return src


def detect_layout(width, height, mode=STEREO_MODE):
    """
    Tentukan apakah frame side-by-side. Mengembalikan "side_by_side" atau "single".
    Resolusi tidak di-hardcode: kita hanya melihat rasio frame yang sebenarnya.
    """
    if mode == "side_by_side":
        return "side_by_side"
    if mode == "separate":
        return "single"
    # mode auto
    if width >= SBS_MIN_RATIO * height:
        return "side_by_side"
    raise ValueError(
        f"Frame {width}x{height} tidak terlihat seperti side-by-side "
        f"(rasio {width / height:.2f} < {SBS_MIN_RATIO}). "
        "Jika kiri dan kanan berasal dari dua sumber terpisah, berikan sumber kedua "
        "(--right) atau set STEREO_MODE = 'separate'. Jika memang side-by-side, "
        "set STEREO_MODE = 'side_by_side'."
    )


def split_side_by_side(frame):
    """
    Belah frame menjadi kiri dan kanan di tengah.
    Konvensi umum: separuh kiri = kamera kiri. Jika terbalik di kameramu,
    tukar hasilnya (lihat parameter swap di StereoSource) -- kalau terbalik,
    disparity akan bernilai negatif/kacau.
    """
    w = frame.shape[1] // 2
    return frame[:, :w].copy(), frame[:, w:2 * w].copy()


class StereoSource:
    """
    Pembungkus sumber stereo: bisa satu video/kamera side-by-side, atau dua
    sumber terpisah. Method read() selalu mengembalikan (ok, left, right).

    Contoh:
        src = StereoSource("video.mp4")                 # side-by-side
        src = StereoSource("left.mp4", "right.mp4")     # terpisah
        src = StereoSource(0)                           # kamera index 0
    """

    def __init__(self, left_src, right_src=None, mode=STEREO_MODE,
                 swap=False, width=None, height=None):
        self.swap = swap
        self.mode = "separate" if right_src is not None else mode
        self.left_src = _parse_source(left_src)
        self.right_src = _parse_source(right_src) if right_src is not None else None
        self.layout = None  # ditentukan saat frame pertama dibaca

        # Cek file ada (khusus path string) supaya pesan error jelas
        for s in (self.left_src, self.right_src):
            if isinstance(s, str) and not os.path.isfile(s):
                raise FileNotFoundError(f"File video tidak ditemukan: {s}")

        self.cap_l = cv2.VideoCapture(self.left_src)
        if not self.cap_l.isOpened():
            raise IOError(f"Gagal membuka sumber video/kamera: {self.left_src}")

        self.cap_r = None
        if self.right_src is not None:
            self.cap_r = cv2.VideoCapture(self.right_src)
            if not self.cap_r.isOpened():
                self.cap_l.release()
                raise IOError(f"Gagal membuka sumber video/kamera: {self.right_src}")

        # Permintaan resolusi hanya berlaku untuk kamera live (file video diabaikan)
        if width and height and isinstance(self.left_src, int):
            self.cap_l.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap_l.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if self.cap_r is not None:
                self.cap_r.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap_r.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # -- properti -----------------------------------------------------------
    @property
    def fps(self):
        fps = self.cap_l.get(cv2.CAP_PROP_FPS)
        # Kamera webcam kadang melaporkan 0; beri nilai aman
        return fps if fps and fps > 0 else 30.0

    @property
    def frame_count(self):
        """Jumlah frame (0 atau negatif untuk kamera live)."""
        return int(self.cap_l.get(cv2.CAP_PROP_FRAME_COUNT))

    # -- baca ---------------------------------------------------------------
    def read(self):
        """Mengembalikan (ok, left, right). ok=False jika video habis/gagal."""
        ok, frame = self.cap_l.read()
        if not ok or frame is None:
            return False, None, None

        if self.cap_r is not None:
            ok_r, frame_r = self.cap_r.read()
            if not ok_r or frame_r is None:
                return False, None, None
            left, right = frame, frame_r
        else:
            if self.layout is None:
                h, w = frame.shape[:2]
                self.layout = detect_layout(w, h, self.mode)
            if self.layout == "side_by_side":
                left, right = split_side_by_side(frame)
            else:
                raise ValueError("Mode 'separate' butuh dua sumber (left dan right).")

        if self.swap:
            left, right = right, left
        return True, left, right

    def release(self):
        self.cap_l.release()
        if self.cap_r is not None:
            self.cap_r.release()


# =============================================================================
# CHESSBOARD
# =============================================================================
def make_object_points(pattern=CHESSBOARD_INNER, square_mm=SQUARE_SIZE_MM):
    """
    Titik 3D chessboard di bidang Z=0, satuan MILIMETER.
    Dengan satuan mm sejak awal, translasi T hasil stereoCalibrate dan matriks Q
    juga otomatis dalam mm, sehingga jarak bisa langsung dikonversi ke cm.
    """
    cols, rows = pattern
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_mm
    return objp


def find_chessboard(gray, pattern=CHESSBOARD_INNER, fast=False, refine=True):
    """
    Cari sudut chessboard pada gambar grayscale.

    fast=True memakai CALIB_CB_FAST_CHECK: pengecekan cepat untuk preview live,
    supaya tidak lag. Untuk kalibrasi sebenarnya pakai fast=False (lebih teliti).
    refine=True menghaluskan posisi sudut sampai sub-piksel (wajib untuk akurasi).
    Mengembalikan (found, corners).
    """
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags += cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if found and refine:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return found, corners


def to_gray(img):
    """Ubah ke grayscale hanya jika perlu (aman untuk gambar yang sudah gray)."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# =============================================================================
# SIMPAN / MUAT KALIBRASI
# =============================================================================
def save_calibration(path, **params):
    """Simpan semua parameter kalibrasi ke file .npz."""
    np.savez(path, **params)


def load_calibration(path=CALIB_FILE):
    """Muat kalibrasi. Memberi pesan jelas jika file belum ada."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"File kalibrasi '{path}' tidak ditemukan. "
            "Jalankan calibrate.py terlebih dahulu."
        )
    data = np.load(path)
    calib = {k: data[k] for k in data.files}
    needed = ["K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q", "image_size"]
    missing = [k for k in needed if k not in calib]
    if missing:
        raise KeyError(f"File kalibrasi tidak lengkap, kunci hilang: {missing}")
    calib["image_size"] = tuple(int(v) for v in calib["image_size"])  # (w, h)
    return calib


def baseline_mm(calib):
    """Baseline = norm dari vektor translasi T (mm)."""
    return float(np.linalg.norm(calib["T"]))


# =============================================================================
# RECTIFICATION
# =============================================================================
class Rectifier:
    """
    Menyimpan peta remap sekali saja (mahal dihitung), lalu dipakai ke tiap frame.
    Ukuran frame harus sama dengan ukuran saat kalibrasi; kalau beda, parameter
    intrinsik tidak berlaku dan hasilnya salah -- jadi kita tolak dengan jelas.
    """

    def __init__(self, calib):
        self.calib = calib
        self.size = calib["image_size"]  # (w, h)
        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            calib["K1"], calib["D1"], calib["R1"], calib["P1"], self.size, cv2.CV_16SC2)
        self.map2x, self.map2y = cv2.initUndistortRectifyMap(
            calib["K2"], calib["D2"], calib["R2"], calib["P2"], self.size, cv2.CV_16SC2)

    def rectify(self, left, right):
        h, w = left.shape[:2]
        if (w, h) != self.size:
            raise ValueError(
                f"Ukuran frame {w}x{h} berbeda dari ukuran kalibrasi "
                f"{self.size[0]}x{self.size[1]}. Gunakan resolusi yang sama "
                "saat kalibrasi dan perekaman video."
            )
        left_r = cv2.remap(left, self.map1x, self.map1y, cv2.INTER_LINEAR)
        right_r = cv2.remap(right, self.map2x, self.map2y, cv2.INTER_LINEAR)
        return left_r, right_r


# =============================================================================
# DISPARITY -> 3D
# =============================================================================
def focal_and_baseline(calib):
    """
    Ambil fokus (piksel) dan baseline (mm) dari matriks proyeksi hasil rectify.
    Setelah rectification, P2[0,3] = -f * B sehingga B = -P2[0,3] / f.
    """
    f = float(calib["P1"][0, 0])
    b = float(-calib["P2"][0, 3] / calib["P2"][0, 0])
    return f, b


def depth_cm_from_disparity(disp, calib):
    """
    Z = f * B / d (rumus dasar stereo). disp dalam piksel (sudah dibagi 16).
    Piksel dengan d <= 0 tidak valid -> NaN supaya tidak ikut dihitung.
    Hasil dalam cm.
    """
    f, b = focal_and_baseline(calib)
    disp = disp.astype(np.float32)
    depth = np.full(disp.shape, np.nan, np.float32)
    valid = disp > 0
    depth[valid] = (f * b / disp[valid]) * MM_TO_CM
    return depth


def reproject_to_cm(disp, Q):
    """
    Peta 3D (X, Y, Z) dalam cm lewat cv2.reprojectImageTo3D.
    Piksel tak valid (d <= 0) diganti NaN; tanpa ini OpenCV memberi Z=10000
    yang merusak median.
    """
    disp = disp.astype(np.float32)
    pts = cv2.reprojectImageTo3D(disp, Q, handleMissingValues=False) * MM_TO_CM
    pts[disp <= 0] = np.nan
    return pts


def median_point_3d(pts_cm, x, y, k=5, min_valid_ratio=0.3):
    """
    Koordinat 3D (cm) di sekitar piksel (x, y) memakai MEDIAN patch k x k.
    Median dipilih karena disparity per piksel berisik; satu piksel salah
    tidak boleh merusak titik ukur. Mengembalikan None jika terlalu sedikit
    piksel valid (area tanpa tekstur / tertutup).
    """
    h, w = pts_cm.shape[:2]
    r = k // 2
    x0, x1 = max(0, int(x) - r), min(w, int(x) + r + 1)
    y0, y1 = max(0, int(y) - r), min(h, int(y) + r + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    patch = pts_cm[y0:y1, x0:x1].reshape(-1, 3)
    valid = np.all(np.isfinite(patch), axis=1)
    if valid.sum() < max(1, int(min_valid_ratio * patch.shape[0])):
        return None
    return np.median(patch[valid], axis=0)


def dist3d(p1, p2):
    """Jarak Euclidean dua titik 3D; None jika salah satu tidak valid."""
    if p1 is None or p2 is None:
        return None
    return float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)))


# =============================================================================
# STATISTIK
# =============================================================================
def iqr_filter(values, k=1.5):
    """
    Buang outlier dengan aturan IQR (di luar Q1-k*IQR .. Q3+k*IQR).
    Dipakai karena ukuran per frame kadang melonjak saat disparity gagal.
    """
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if arr.size < 4:
        return arr
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    return arr[(arr >= q1 - k * iqr) & (arr <= q3 + k * iqr)]


def summarize(values):
    """Ringkasan (n, median, mean, std) setelah outlier dibuang."""
    clean = iqr_filter(values)
    if clean.size == 0:
        return {"n": 0, "median": np.nan, "mean": np.nan, "std": np.nan}
    return {
        "n": int(clean.size),
        "median": float(np.median(clean)),
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean)),
    }


# =============================================================================
# GAMBAR / OVERLAY
# =============================================================================
def put_label(img, text, org, color=(255, 255, 255), scale=0.6, thickness=1):
    """Teks dengan latar gelap tipis agar terbaca di background apa pun."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + base), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_horizontal_lines(img, step=40, color=(0, 255, 0)):
    """Garis horizontal tiap `step` piksel; bukti titik sama ada di baris sama."""
    out = img.copy()
    for y in range(0, out.shape[0], step):
        cv2.line(out, (0, y), (out.shape[1] - 1, y), color, 1)
    return out


def stack_side_by_side(left, right):
    """Gabungkan dua gambar bersebelahan untuk ditampilkan/disimpan."""
    return np.hstack([left, right])


# =============================================================================
# SELF-TEST
# =============================================================================
if __name__ == "__main__":
    print("utils.py OK")
    print(f"Chessboard inner corners : {CHESSBOARD_INNER}")
    print(f"Ukuran kotak             : {SQUARE_SIZE_MM} mm")
    objp = make_object_points()
    print(f"Object points            : {objp.shape}, "
          f"sudut terjauh = {objp[-1, 0]:.0f} x {objp[-1, 1]:.0f} mm")
    print(f"Mode stereo              : {STEREO_MODE}")
    print("Contoh summarize         :", summarize([170, 171, 169, 170.5, 250]))