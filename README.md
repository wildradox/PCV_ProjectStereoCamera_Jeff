# StereoMeasure: Mengukur Tinggi Orang dan Ukuran Benda dengan Stereo Camera

Program computer vision untuk mengukur **ukuran asli (dalam cm)** seseorang dan benda yang dipegangnya dari video yang direkam dengan **rig stereo camera yang dikalibrasi sendiri**. Dibuat hanya dengan **Python**, **OpenCV**, dan **NumPy**.

---

## Daftar Isi
1. [Deskripsi Proyek](#deskripsi-proyek)
2. [Setup Hardware](#setup-hardware)
3. [Alur Kerja](#alur-kerja)
4. [Cara Menjalankan](#cara-menjalankan)
5. [Mengulang Eksperimen Tanpa Antre Kamera Lagi](#mengulang-eksperimen-tanpa-antre-kamera-lagi)
6. [Struktur Proyek](#struktur-proyek)
7. [Teori: Cara Kerja Pengukuran Stereo](#teori-cara-kerja-pengukuran-stereo)
8. [Output](#output)
9. [Hasil dan Evaluasi](#hasil-dan-evaluasi)
10. [Pembahasan](#pembahasan)
11. [Rencana Eksperimen 2](#rencana-eksperimen-2)
12. [Keterbatasan](#keterbatasan)
13. [Troubleshooting](#troubleshooting)

---

## Deskripsi Proyek
**StereoMeasure** membaca video stereo *side-by-side* (kiri | kanan, 3840x1080) berisi seseorang yang berdiri di depan kamera sambil memegang satu benda, lalu menghitung:

* **Subjek:** tinggi badan orang tersebut.
* **Benda yang dipegang:** panjang, lebar, dan tinggi (sebatas yang terlihat kamera).
* **Jarak:** jarak kamera ke orang dan ke benda.

Yang membedakan proyek ini: tidak ada data apa pun dari pabrikan kamera. Rig dikalibrasi sendiri pakai chessboard, gambarnya di-*rectify* dari hasil kalibrasi itu, dan semua angka cm di hasil akhir diturunkan dari **disparity dan triangulasi**, bukan tebakan rasio piksel ke cm. Hasilnya lalu dibandingkan dengan ukuran asli yang diukur manual (ground truth) untuk menghitung error.

Batasan proyek:
* Kamera: dua kamera USB (indeks perangkat 1 dan 2 di laptop perekam) yang dipasang kaku berdampingan, lalu digabung jadi satu frame side-by-side oleh `camera.py`.
* Kalibrasi: dilakukan sendiri dengan chessboard (10x7 kotak, 9x6 sudut dalam, **25 mm per kotak**).
* Video: direkam sendiri, memegang satu benda yang ukuran aslinya bisa diukur.
* Library: hanya OpenCV dan NumPy (ditambah modul standar Python).
* Input: video, bukan foto.

---

## Setup Hardware

| Item | Nilai |
|------|-------|
| Kamera | Dua kamera USB terpisah (sebenarnya bisa sampai 3840x2160, tapi dipakai di 1920x1080) |
| Indeks perangkat | 1 = kiri, 2 = kanan (`DUAL_INDICES` di `camera.py`). Kalau sisinya tertukar, `calibrate.py` mendeteksinya dan menyimpan `swap = 1` |
| Mode per kamera | 1920x1080, MJPG, minta 30 fps |
| Frame gabungan | 3840x1080 (`np.hstack` kiri dan kanan) |
| Baseline | sekitar 10,9 cm (hasil kalibrasi, lihat bagian Hasil) |
| Pemasangan | Kedua kamera ditempel pada satu batang yang kaku. **Kamera bergeser sedikit saja setelah kalibrasi, kalibrasinya tidak berlaku lagi** |
| Fokus | Autofocus dimatikan lewat kode (usaha terbaik). Jangan ubah fokus atau zoom selama sesi |
| USB | Dua port USB berbeda, langsung ke laptop (jangan lewat hub). Tutup Zoom, OBS, dan aplikasi Camera |
| Sinkronisasi | **Tidak ada sinkronisasi hardware.** `camera.py` memanggil `grab()` di kedua kamera dulu baru `retrieve()` supaya selisih waktunya kecil, tapi subjek tetap harus diam |

---

## Alur Kerja
Proyek dipecah jadi beberapa skrip kecil, satu skrip satu tugas. Semuanya memakai pengaturan di `utils.py` dan dijalankan berurutan:

1. **Ambil gambar kalibrasi** (`capture_calib.py`)
   * Pegang chessboard dengan dua tangan di depan kamera, lalu diam sebentar.
   * Pasangan gambar disimpan otomatis kalau papan terdeteksi di gambar kiri DAN kanan, tidak bergerak, dan posenya berbeda dari pasangan yang disimpan sebelumnya.
   * Petunjuk di layar ("Saran") memberi tahu posisi dan kemiringan mana yang masih kurang.
   * Tekan **`SPACE`** untuk menyimpan paksa (mode manual), **`Q`** untuk selesai.
2. **Kalibrasi** (`calibrate.py`)
   * Mengkalibrasi kamera kiri, kamera kanan, lalu pasangan stereonya, dan menghitung rectification. Hasil disimpan di `calib.npz`.
3. **Rekam video** (`record_video.py`)
   * Berdiri tegak di tengah, **kepala sampai kaki harus masuk di gambar hasil rectify**, dengan latar polos. Jarak yang dibutuhkan bergantung pada focal length hasil rectify (lihat [Error Propagation dan Field of View](#7-error-propagation-dan-field-of-view)). Dengan kalibrasi sekarang (`--alpha 0`), artinya sekitar 3,3 sampai 3,5 m untuk orang setinggi 170 cm.
   * Berdiri diam. Pegang benda di depan dada, sisi terpanjang menghadap kamera, jangan tertutup tangan.
   * Tekan **`Q`** untuk menghentikan rekaman lebih awal.
4. **Bukti rectification** (`rectify_demo.py`)
   * Menunjukkan bahwa titik yang sama berada di baris yang sama pada kedua gambar.
5. **Ukur** (`measure.py`)
   * Gambar kotak (ROI) mengelilingi orang (kepala sampai kaki), lalu mengelilingi benda, pada frame pertama.
   * **`SPACE`** = jeda, **`S`** = screenshot, **`Q`** = keluar.
   * Jendela **"Tuning SGBM"** punya trackbar untuk mengubah parameter disparity secara langsung.
   * Mode `--manual` memungkinkan klik titik sendiri kalau segmentasi otomatis gagal.
6. **Evaluasi** (`evaluate.py`)
   * Membandingkan hasil program dengan ukuran asli di `ground_truth.json`.

> Penting: setelah kalibrasi dimulai, **jangan** ubah fokus, zoom, resolusi, atau posisi kamera sampai video selesai direkam. Perubahan apa pun membuat kalibrasi tidak valid.

---

## Cara Menjalankan

### Prasyarat
Pastikan **Python 3.8+** sudah terpasang. Library yang dibutuhkan:
* `opencv-python` (capture video, kalibrasi, rectification, disparity)
* `numpy` (operasi matriks dan matematika)

### Langkah Instalasi
1. Unduh atau clone repositori yang berisi semua skrip.
2. Buka terminal di folder proyek. Sebaiknya simpan folder proyek di luar folder yang disinkronkan cloud (misalnya `C:\stereo`), karena menulis video besar ke folder yang disinkronkan bisa memperlambat perekaman. Folder OneDrive termasuk yang sering bikin masalah.
3. Pasang dependensi:
   ```bash
   pip install opencv-python numpy
   ```
4. Pastikan `utils.py` ada di folder yang sama dengan skrip lain.
5. Ukur satu kotak chessboard yang sudah dicetak dengan penggaris. Kalau bukan 25 mm, ubah `SQUARE_SIZE_MM` di `utils.py`.

### Menjalankan Step by Step
Jalankan setiap skrip **dari terminal lengkap dengan argumennya**. Tombol Run/Debug di editor tidak mengirim argumen, padahal `measure.py` butuh `--video`.

```bash
# 1. Ambil pasangan chessboard (target 25-30 pasang, variasikan posisi, jarak, dan kemiringan)
python capture_calib.py

# 2. Kalibrasi (target: semua RMS < 0.5 px; 0.5-1.0 masih bisa dipakai; > 1.0 berarti ulangi langkah 1)
#    --alpha 1.0 mempertahankan lebih banyak field of view (disarankan, lihat Error Propagation)
python calibrate.py --alpha 1.0

# 3. Rekam video pengukuran
python record_video.py --duration 15 --countdown 5 --out video_stereo.mp4

# 4. Bukti rectification
python rectify_demo.py --video video_stereo.mp4 --frame 60

# 5. Ukur
python measure.py --video video_stereo.mp4

# 6. Evaluasi (isi ground_truth.json dulu)
python evaluate.py
```

### Opsi Tambahan
```bash
python capture_calib.py --manual                 # simpan hanya saat SPACE ditekan
python capture_calib.py --video recording.mp4    # ambil dari file video, bukan kamera
python calibrate.py --alpha 1.0                  # pertahankan seluruh field of view (ada border hitam)
python calibrate.py --full-distortion            # bebaskan k3, untuk lensa sangat lebar
python measure.py --video video_stereo.mp4 --scale 1.0   # resolusi penuh, lebih lambat, lebih akurat
python measure.py --video video_stereo.mp4 --manual      # klik titik secara manual
python measure.py --video video_stereo.mp4 --person-roi 300,40,260,480 --object-roi 420,200,60,120 --no-show
```

Sumber kamera default-nya `auto`, yaitu membuka dua kamera yang tercantum di `DUAL_INDICES` (`camera.py`). Untuk memakai indeks lain, ubah `DUAL_INDICES`. `--source 1` membuka satu kamera yang sudah menghasilkan frame side-by-side.

### Format Ground Truth
`ground_truth.json` (semua dalam cm). **Hapus setiap baris yang tidak punya nilai asli yang valid**, karena `evaluate.py` membandingkan setiap key yang ditemukannya. Untuk rekaman tanpa benda yang dipegang, sisakan key orang saja.

```json
{
  "tinggi_orang": 170.0,
  "panjang_obj": 25.0,
  "lebar_obj": 7.0,
  "tinggi_obj": 25.0,
  "jarak_orang": 200.0,
  "jarak_obj": 180.0
}
```

---

## Mengulang Eksperimen Tanpa Antre Kamera Lagi
Kamera dipakai bergantian, jadi semua langkah yang butuh kamera harus selesai dalam **satu sesi**. Aturannya: uji semuanya di rumah, kerjakan semua langkah kamera sekaligus, cek hasil tiap langkah sebelum lanjut, dan baru kembalikan kamera setelah semua checkpoint lolos.

### Sebelum sesi (di rumah)
1. Jalankan `rectify_demo.py`, `measure.py`, dan `evaluate.py` pada `calib.npz` dan video yang sudah ada. Perbaiki semua error sekarang.
2. Ukur satu kotak chessboard dengan penggaris dan atur `SQUARE_SIZE_MM`.
3. Siapkan: chessboard yang datar dan kaku, meteran, lakban kertas untuk menandai jarak di lantai, batang kaku untuk dua kamera, benda yang panjang, lebar, dan tingginya sudah diukur, serta flashdisk.

### Selama sesi

| # | Langkah | Perintah | Checkpoint (harus lolos sebelum lanjut) |
|---|---------|----------|------------------------------------------|
| 1 | Pasang kamera sesejajar mungkin, ukur jarak antar lensa dengan penggaris | - | Jarak sudah dicatat. Kamera tidak disentuh lagi |
| 2 | Tes kedua kamera | `python capture_calib.py --manual` | Dua gambar tajam, fokus tidak bolak-balik |
| 3 | Ambil pasangan gambar kalibrasi | `python capture_calib.py` | Minimal 25 pasang, semua saran pose terpenuhi |
| 4 | Kalibrasi | `python calibrate.py --alpha 1.0` | RMS < 0.5 px (maks 1.0), minimal 20 pasang terpakai, selisih baris rata-rata < 0.5 px, baseline selisih maksimal 5 mm dari penggaris, tidak ada peringatan zoom |
| 5 | Ukur ground truth dengan meteran | - | `ground_truth.json` terisi (tinggi orang, ukuran benda, jarak) |
| 6 | Rekaman uji | `python record_video.py --duration 3 --countdown 3 --out test.mp4`, lalu `python rectify_demo.py --video test.mp4 --frame 30` | Kepala dan kaki sepenuhnya masuk di gambar rectify |
| 7 | Rekaman sungguhan, minimal 3 take dengan nama file berbeda | `python record_video.py --duration 15 --countdown 5 --out take1.mp4` | Orang benar-benar diam, tidak ada error baca frame |
| 8 | Validasi di tempat | `rectify_demo.py`, `measure.py`, `evaluate.py` pada `take1.mp4` | Median selisih baris < 1 px, ukuran masuk akal |

Kalau ada checkpoint yang gagal, ulangi langkah itu saat itu juga selagi kamera masih terpasang.

### Setelah sesi
Backup `calib.npz`, `calib_images/`, semua video, `ground_truth.json`, `rectified_proof.png`, `before_rectification.png`, `hasil_evaluasi.txt`, dan output terminal dari `calibrate.py`.

---

## Struktur Proyek
```
.
├── utils.py            # konfigurasi bersama dan fungsi bantu
├── camera.py           # membuka dua kamera USB (atau satu kamera side-by-side) jadi satu frame
├── cek_kamera.py       # helper opsional: menampilkan resolusi tiap indeks kamera dan menyimpan snapshot
├── capture_calib.py    # ambil pasangan gambar chessboard (mode otomatis)
├── calibrate.py        # kalibrasi kiri, kanan, stereo, dan stereoRectify
├── record_video.py     # rekam video stereo side-by-side
├── rectify_demo.py     # bukti rectification
├── measure.py          # disparity, jarak, dan pengukuran
├── evaluate.py         # perbandingan dengan ground truth
├── ground_truth.json   # ukuran asli hasil ukur manual (cm)
├── calib_images/
│   ├── left/
│   └── right/
└── calib.npz           # output calibrate.py
```

---

## Teori: Cara Kerja Pengukuran Stereo

Pipeline ini menghubungkan geometri kamera tingkat dasar dengan logika pengukuran. Rinciannya:

### 1. Model Kamera Pinhole dan Kalibrasi
* **Teori:** Titik 3D (X, Y, Z) dalam koordinat kamera diproyeksikan ke piksel (u, v) lewat matriks intrinsik K:

  ```
  s * [u, v, 1]^T = K * [X, Y, Z]^T

  K = | fx  0  cx |
      |  0 fy  cy |
      |  0  0   1 |
  ```
  `fx, fy` adalah focal length dalam piksel dan `(cx, cy)` adalah titik pusat optik. Lensa asli juga punya distorsi, dimodelkan dengan koefisien radial `k1, k2, k3` dan tangensial `p1, p2`.
* **Implementasi:** Posisi 3D sudut chessboard sudah diketahui dari ukuran kotak (25 mm, bidang Z = 0). Sudut 2D dideteksi dengan `cv2.findChessboardCorners` dan dihaluskan dengan `cv2.cornerSubPix`. Lalu `cv2.calibrateCamera` meminimalkan **reprojection error** (jarak antara sudut yang terdeteksi dan sudut hasil proyeksi ulang model). RMS dari error ini jadi skor kualitasnya. `k3` dikunci secara default (`CALIB_FIX_K3`) karena dengan hanya 20-30 gambar, `k3` cenderung overfit dan membengkokkan tepi gambar.

### 2. Kalibrasi Stereo
* **Teori:** Posisi kamera kanan relatif terhadap kamera kiri dinyatakan dengan rotasi R dan translasi T:

  ```
  X_kanan = R * X_kiri + T
  ```
  Norma T adalah **baseline** B (jarak antar pusat lensa).
* **Implementasi:** `cv2.stereoCalibrate` memperkirakan R dan T dari pasangan chessboard yang sama, dengan `CALIB_FIX_INTRINSIC` supaya intrinsik tiap kamera (yang sudah diestimasi baik dari banyak gambar) tidak ikut terganggu. Karena ukuran kotak dalam mm, T juga dalam mm. Kalau sisi kiri dan kanan tertukar (T[0] > 0), `calibrate.py` menukarnya otomatis dan menyimpan `swap = 1`.

### 3. Rectification dan Epipolar Geometry
* **Teori:** Titik di gambar kiri berpasangan dengan titik di sepanjang sebuah garis (garis epipolar) di gambar kanan. Untuk kamera yang tidak sejajar sempurna, garis ini miring, sehingga pencarian korespondensi jadi 2D dan mahal. Rectification memutar kedua pandangan sehingga bidang gambarnya sejajar dan sebidang, yang membuat semua garis epipolar **horizontal**. Titik fisik yang sama lalu berada di **baris (y) yang sama** di kedua gambar, dan pencocokan cukup 1D di sepanjang baris itu.
* **Implementasi:** `cv2.stereoRectify` menghasilkan R1, R2, P1, P2, dan Q. `cv2.initUndistortRectifyMap` dan `cv2.remap` melakukan warp tiap frame. Buktinya dibuat kuantitatif:
  * `calibrate.py`: selisih baris sudut chessboard setelah rectification.
  * `rectify_demo.py`: pencocokan fitur ORB kiri-kanan, lalu median `|y_kiri - y_kanan|` sebelum vs sesudah (target: di bawah 1 px sesudahnya). Garis hijau horizontal tiap 40 px digambar sebagai bukti visual.
* **Efek samping:** kalau kedua kamera sedikit menghadap ke dalam (*toed in*), rectification memutar pandangan kembali ke posisi sejajar, yang memotong gambar dan memperbesar focal length. `--alpha 0` memotong semua piksel tidak valid (zoom terbesar), `--alpha 1.0` mempertahankan semua piksel (zoom terkecil, ada border hitam).

### 4. Disparity (Stereo Matching)
* **Teori:** Setelah rectification, titik 3D yang sama muncul di `(x_L, y)` pada gambar kiri dan `(x_R, y)` pada gambar kanan. Selisihnya adalah disparity:

  ```
  d = x_L - x_R
  ```
  Objek dekat punya disparity besar, objek jauh punya disparity kecil.
* **Implementasi:** `cv2.StereoSGBM` (Semi-Global Block Matching) mencocokkan blok di sepanjang baris dan menambahkan penalti kehalusan (P1, P2) supaya piksel bertetangga punya disparity yang konsisten. Parameter utamanya `numDisparities`, `blockSize`, `uniquenessRatio`, dan `speckleWindowSize`. Hasilnya dihaluskan dengan median blur.

### 5. Dari Disparity ke Jarak dan Koordinat 3D
* **Teori:** Dari segitiga sebangun pada susunan stereo yang sejajar:

  ```
  Z = f * B / d
  X = (x - cx) * Z / f
  Y = (y - cy) * Z / f
  ```
  `Z` adalah jarak ke kamera, `f` adalah focal length setelah rectification (piksel), `B` adalah baseline, dan `d` adalah disparity.
* **Implementasi:** Matriks Q dari `stereoRectify` dan `cv2.reprojectImageTo3D` mengubah peta disparity jadi peta (X, Y, Z) untuk setiap piksel (dalam mm, lalu dikonversi ke cm). Program mengecek konsistensinya: selisih median antara Z dari rumus `f*B/d` dan Z dari reproject Q adalah 0,000 cm, jadi keduanya sama.

### 6. Pengukuran Ukuran Asli
* **Teori:** Karena setiap piksel sudah punya koordinat 3D dalam cm, ukuran fisik tinggal jarak Euclidean antara dua titik 3D:

  ```
  panjang = sqrt( (X1-X2)^2 + (Y1-Y2)^2 + (Z1-Z2)^2 )
  ```
  Memakai jarak 3D (bukan selisih piksel mentah) membuat hasilnya tidak bergantung pada seberapa jauh subjek berdiri dari kamera.
* **Implementasi:**
  * **Tinggi orang:** orang disegmentasi sebagai piksel yang kedalamannya sama dengan badan (pita sekitar +-45 cm). Bidang lantai diperkirakan dengan **RANSAC** lalu dibuang, dan komponen terhubung terbesar yang dipertahankan. Tinggi adalah jarak 3D dari puncak kepala ke bidang lantai. Kalau kepala atau kaki terpotong frame, frame itu diberi tanda dan tingginya tidak dicatat.
  * **Ukuran benda:** `cv2.grabCut` pada frame pertama membangun histogram warna HSV benda. Di tiap frame, kemiripan warna digabung dengan pita kedalaman (+-10 cm) di sekitar posisi benda sebelumnya. Panjang (sisi terpanjang), lebar (sisi terpendek), dan tinggi (ukuran vertikal) dihitung dari mask benda sebagai jarak 3D.
  * **Stabilisasi:** titik diambil sebagai median dari patch kecil supaya tahan noise. Hasil per frame dirangkum sebagai median, rata-rata, dan standar deviasi setelah outlier dibuang dengan **aturan IQR**.

### 7. Error Propagation dan Field of View
* **Error kedalaman.** Turunan `Z = f * B / d` terhadap `d`:

  ```
  dZ = Z^2 / (f * B) * dd
  ```
  Error kedalaman tumbuh **kuadratik** terhadap jarak. Error disparity setengah piksel di 3,4 m jauh lebih merusak daripada di 1,5 m. Program memberi peringatan di atas 300 cm (batasnya diatur di `utils.py`).
* **Field of view.** Gambar hasil rectify berukuran sama dengan gambar kamera (1920x1080), tapi dengan focal length `f_rect` yang lebih besar. Tinggi yang muat di gambar pada jarak Z adalah:

  ```
  tinggi terlihat = (tinggi gambar / f_rect) * Z = (1080 / f_rect) * Z
  ```
  Untuk rig ini dengan `--alpha 0` (`f_rect` = 2003 px), tinggi yang terlihat hanya sekitar 0,54 x Z:

  | Jarak Z | Tinggi terlihat | Error kedalaman per 1 px disparity |
  |---------|-----------------|------------------------------------|
  | 1,5 m | 0,81 m | sekitar 1,0 cm |
  | 2,0 m | 1,08 m | sekitar 1,8 cm |
  | 2,5 m | 1,35 m | sekitar 2,9 cm |
  | 3,0 m | 1,62 m | sekitar 4,1 cm |
  | 3,5 m | 1,89 m | sekitar 5,6 cm |

  (dihitung dengan f = 2003 px dan B = 108,73 mm; titik utama dekat dengan pusat gambar secara vertikal.)

  Ini inti trade-off eksperimennya: berdiri **lebih dekat** membuat error kedalaman lebih kecil, tapi orang setinggi 170 cm (plus margin) baru muat penuh di sekitar **3,3 - 3,5 m**. Pilihannya: rekam tes tinggi badan di jarak itu, dan/atau kalibrasi ulang dengan `--alpha 1.0` (tidak perlu ambil gambar baru) untuk melebarkan field of view dengan konsekuensi ada border hitam. Mengukur benda dan jarak tidak butuh seluruh badan, jadi bisa direkam lebih dekat (misalnya 2,0 m dan 2,5 m).
* **Sumber error lain:**

  | Sumber | Penjelasan |
  |--------|------------|
  | Skala kalibrasi | `SQUARE_SIZE_MM` berbeda dari kotak yang dicetak, sehingga semua ukuran meleset ke arah yang sama |
  | Kualitas kalibrasi | RMS tinggi, atau variasi pose terlalu sedikit |
  | Sinkronisasi kamera | Dua kamera USB tidak tersinkron secara hardware. Gerakan apa pun antara frame kiri dan kanan mengubah disparity |
  | Noise disparity | Permukaan polos tanpa tekstur, pencahayaan jelek |
  | Segmentasi | Tepi mask meleset 1-2 px, benda tertutup tangan, rambut hitam tanpa disparity |
  | Resolusi kerja | Pengukuran berjalan pada gambar yang diperkecil demi kecepatan (pakai `--scale 1.0` untuk akurasi lebih tinggi) |

### 8. Arsitektur Software
* **Membuka kamera (`camera.py`):**
  * Mode default (`auto`) membuka dua kamera USB di `DUAL_INDICES` (1 dan 2), masing-masing 1920x1080 MJPG, autofocus mati, dan buffer satu frame. `DualCamera.read()` mengambil (`grab`) kedua kamera dulu, baru mengambil frame-nya (`retrieve`), lalu menumpuknya jadi satu frame 3840x1080.
  * Kalau rig ganda tidak bisa dibuka, program mencari indeks 0 - 3 untuk satu kamera yang menghasilkan frame side-by-side. Path file video juga diterima.
  * Backend (DSHOW, MSMF, V4L2) dicoba sesuai platform. MJPG diminta karena format mentah biasanya dibatasi ke fps sangat rendah di resolusi tinggi.
* **Konfigurasi bersama (`utils.py`):**
  * Ukuran chessboard, ukuran kotak, folder default, dan batas jarak yang masih andal ada di satu file, jadi mengubah satu nilai di sana otomatis berlaku di semua skrip.
* **Quality gate:**
  * `calibrate.py` otomatis membuang pasangan gambar dengan error per-gambar tinggi (maksimal 30% dari pasangan), dan setiap tahap mencetak penilaian kualitas supaya kalibrasi yang buruk ketahuan sebelum merusak pengukuran.

---

## Output

| File | Dihasilkan oleh | Isi |
|------|-----------------|-----|
| `calib_images/left`, `calib_images/right` | `capture_calib.py` | Pasangan gambar chessboard |
| `calib.npz` | `calibrate.py` | K, distorsi, R, T, E, F, R1, R2, P1, P2, Q, ROI, RMS, baseline |
| `video_stereo.mp4` | `record_video.py` | Video stereo side-by-side |
| `rectified_proof.png` | `rectify_demo.py` | Gambar kiri dan kanan setelah rectification dengan garis hijau horizontal tiap 40 px |
| `before_rectification.png` | `rectify_demo.py` | Perbandingan sebelum rectification |
| `output_measured.mp4` | `measure.py` | Video beranotasi ukuran dan jarak |
| `hasil_pengukuran.csv` | `measure.py` | Hasil pengukuran per frame |
| `hasil_evaluasi.txt` | `evaluate.py` | Tabel perbandingan dan analisis sumber error otomatis |

Contoh format output `evaluate.py` (error = estimasi - asli, error relatif = error / asli x 100%):
```
Ukuran          Estimasi     Asli   Err abs   Err rel     Std  n valid
                    (cm)     (cm)      (cm)       (%)    (cm)
----------------------------------------------------------------------
tinggi_orang         ...      ...       ...       ...     ...      ...
panjang_obj          ...      ...       ...       ...     ...      ...
lebar_obj            ...      ...       ...       ...     ...      ...
tinggi_obj           ...      ...       ...       ...     ...      ...
jarak_orang          ...      ...       ...       ...     ...      ...
jarak_obj            ...      ...       ...       ...     ...      ...
```

---

## Hasil dan Evaluasi

Bagian ini melaporkan **Eksperimen 1**, yaitu proses pertama yang menjalankan seluruh pipeline dari ujung ke ujung. Rencana untuk Eksperimen 2 ada di [bagian tersendiri](#rencana-eksperimen-2).

### Ringkasan Eksperimen 1

| Item | Nilai |
|------|-------|
| Input | Video stereo side-by-side (kiri \| kanan), di dalam ruangan lab |
| Frame diproses | 76 frame (frame 15 sampai 165, setiap 2 frame) |
| Video output | `output_measured.mp4` (1920x540: tampilan kiri beranotasi + peta disparity) |
| Data output | `hasil_pengukuran.csv` |
| Status | Pipeline berjalan sampai selesai. Kalibrasi dan rectification sudah baik, tapi nilai pengukuran **belum akurat** |

### Hasil Kalibrasi

| Parameter | Nilai |
|-----------|-------|
| RMS kamera kiri | 0,331 px |
| RMS kamera kanan | 0,332 px |
| RMS stereo | 0,531 px |
| Baseline | 108,73 mm = 10,87 cm |
| Translasi T (mm) | (-108,319, -1,085, 9,349) |
| Focal length kiri (asli) | fx 1569,5 px, fy 1563,2 px |
| Focal length kanan (asli) | fx 1585,6 px, fy 1576,7 px |
| Titik utama kiri | (1030,0, 539,3) |
| Titik utama kanan | (1075,2, 556,0) |
| Focal length setelah rectification (`--alpha 0`) | 2003,0 px |
| Selisih baris sudut setelah rectification | rata-rata 0,508 px, maks 2,400 px |
| Kiri/kanan tertukar | tidak |
| Pasangan diambil / dipakai | 31 diambil, semuanya terdeteksi di kedua gambar; 26 dipakai (5 pasangan dengan error per-gambar di atas 1,0 px dibuang otomatis: pair_0001, 0013, 0024, 0028, 0030) |

Rotasi kamera kanan terhadap kiri (dari R): sekitar **7,0 derajat** di sumbu vertikal (kamera menghadap ke dalam) dan sekitar **3,3 derajat** di sumbu horizontal, hampir tanpa roll. Penilaian `calibrate.py`: **cukup** (RMS terburuk 0,531 px, di rentang 0,5 - 1,0 px). RMS tiap kamera (0,33 px) sudah bagus, sedangkan RMS stereo sedikit di atas target 0,5 px. Titik utama berada 70 px (kiri) dan 115 px (kanan) di sebelah kanan pusat gambar (960 px), wajar untuk kamera USB murah dan sudah ditangani oleh K hasil kalibrasi.

Tiga hal yang perlu dicatat:

* **Rectification memperbesar gambar.** Focal length naik dari 1569,5 px ke 2003,0 px (sekitar 28 persen), mendekati batas peringatan 30 persen. Dengan `--alpha 0`, tepi gambar dipotong sehingga field of view yang bisa dipakai menyempit (tinggi terlihat hanya sekitar 0,54 x jarak, lihat bagian Teori). Ini salah satu alasan orang tidak muat di gambar rectify saat berdiri dekat.
* **Baseline pendek (10,87 cm).** Baseline pendek menghasilkan disparity kecil di jarak jauh, jadi akurasi kedalaman berkurang.
* **Kamera menghadap ke dalam sekitar 7 derajat.** Ini dikoreksi oleh rectification tapi mengorbankan field of view. Memasang kamera lebih sejajar di sesi berikutnya akan mengurangi zoom.

Perubahan kedalaman akibat error disparity 1 px, dengan f = 2003 px dan B = 108,73 mm:

| Jarak Z | Error kedalaman per 1 px disparity |
|---------|------------------------------------|
| 1,5 m | sekitar 1,0 cm |
| 2,0 m | sekitar 1,8 cm |
| 2,5 m | sekitar 2,9 cm |
| 3,4 m | sekitar 5,3 cm |

### Bukti Rectification

Pasangan gambar hasil rectify (`rectified_proof.png`) dengan garis hijau horizontal tiap 40 px menunjukkan bahwa titik fisik yang sama berada di baris yang sama pada kedua gambar. Contoh yang terlihat: kacamata dan mata orang, badge di bahu, laptop dan kursi di sisi kiri, serta tepi lemari di sisi kanan, semuanya jatuh di garis hijau yang sama pada gambar kiri dan kanan. Secara visual, rectification-nya **baik**.

Pengecekan kuantitatif pada sudut chessboard kalibrasi: selisih baris rata-rata **0,508 px**, maksimum **2,400 px**.

Pengecekan dengan pencocokan fitur ORB (`rectify_demo.py`, frame 60):

| | Median selisih baris (px) | Rata-rata terpangkas (px) | Jumlah titik cocok |
|---|---|---|---|
| Sebelum rectification | 74,65 | 72,18 | 996 |
| Sesudah rectification | 0,60 | 0,66 | 1131 |

Median selisih baris turun dari **74,65 px menjadi 0,60 px**, di bawah target 1 px. `rectify_demo.py` menilai rectification-nya baik. (Pada pengujian sebelum kalibrasi ulang, hasilnya malah 0,00 px median dan 0,32 px rata-rata terpangkas dengan 949 titik cocok. Keduanya sama-sama lolos target.)

### Hasil Pengukuran (Eksperimen 1)

Ringkasan `hasil_pengukuran.csv` dari proses `measure.py` terakhir (median setelah outlier dibuang dengan IQR, seperti di `evaluate.py`):

| Besaran | Median (cm) | Std (cm) | Frame valid | Keterangan |
|---------|-------------|----------|-------------|------------|
| Tinggi orang | 117,6 | 3,17 | 48 / 76 | Tinggi asli 169 cm, jadi terukur 30 persen terlalu kecil |
| Panjang benda | 50,0 | 19,83 | 70 / 76 | Sangat tidak stabil |
| Lebar benda | 23,5 | 12,53 | 62 / 76 | Sangat tidak stabil |
| Tinggi benda | 49,9 | 22,24 | 70 / 76 | Sangat tidak stabil |
| Jarak ke orang | 314,1 | 57,47 | 68 / 76 | Orang berjalan mendekati kamera |
| Jarak ke benda | 708,1 | 7,81 | 70 / 76 | Jauh lebih besar dari jarak orang |

Frame yang ditandai "kepala/kaki terpotong frame": 13 dari 76 (frame 123 sampai 147).

Catatan: `measure.py` sempat dijalankan dua kali dengan ROI benda yang berbeda. Pada proses pertama, kedalaman awal benda 331 cm (ROI jatuh di dekat orang) dan jarak benda median 333,8 cm. Pada proses kedua, kedalaman awal benda 681 cm (ROI jatuh di latar belakang) dan median 708,1 cm. Perbedaan ini menegaskan bahwa hasil benda tidak bermakna, karena memang tidak ada benda yang dipegang di video ini.

Perilaku terhadap waktu:

| Frame | Pengamatan |
|-------|------------|
| 15 - 45 | Orang di sekitar 343 sampai 334 cm. Tinggi stabil sekitar 116 sampai 117 cm |
| 47 - 113 | Orang bergerak dari sekitar 333 ke 258 cm. Tinggi melompat antara 117 dan 148 cm |
| 115 - 121 | Orang di sekitar 237 sampai 202 cm. Tinggi turun dari 110 ke 100 cm |
| 123 - 147 | Orang di sekitar 189 sampai 237 cm. Kepala atau kaki keluar frame, tinggi tidak dicatat |
| 149 - 165 | Pengukuran orang hilang (satu outlier 30 cm di frame 149). Nilai benda bertahan di sekitar 690 cm |

### Perbandingan dengan Ukuran Asli (Eksperimen 1)

Tinggi badan diukur manual: 169 cm. Hanya satu besaran yang punya ground truth valid di klip ini:

| Besaran | Estimasi (cm) | Asli (cm) | Error (cm) | Error (%) |
|---------|---------------|-----------|------------|-----------|
| Tinggi orang | 117,6 | 169,0 | -51,4 | -30,4 |

Besaran lain **tidak dievaluasi** karena alasan berikut:

* **Benda:** video Eksperimen 1 tidak berisi benda yang dipegang, sehingga panjang, lebar, dan tinggi benda tidak punya nilai asli. Tracker-nya menempel pada daerah latar belakang.
* **Jarak:** orang berjalan mendekati kamera (dari sekitar 343 cm ke sekitar 172 cm), jadi tidak ada satu jarak asli untuk dibandingkan.

Saat `evaluate.py` dijalankan, `ground_truth.json` masih berisi angka contoh untuk benda dan jarak (panjang 25, lebar 7, tinggi 25, jarak orang 200, jarak benda 180). Hasilnya rata-rata error relatif 140,0%, tetapi angka itu **tidak boleh dipakai sebagai hasil**, karena lima dari enam baris dibandingkan dengan nilai yang bukan hasil ukur sungguhan. Satu-satunya baris yang valid adalah tinggi orang (error -30,2% pada proses itu, -30,4% pada perhitungan di atas).

> `ground_truth.json` untuk klip ini seharusnya hanya berisi `tinggi_orang` (169). Kalau key benda dan jarak dibiarkan, `evaluate.py` ikut menghitung error untuk keduanya dan rata-rata semua baris jadi tidak bermakna. Akurasi jarak dievaluasi terpisah pada rekaman di mana orang berdiri diam di 2,0 m dan 2,5 m (Eksperimen 2).

---

## Pembahasan

Kalibrasi dan rectification sudah baik, jadi geometri bukan sumber error utama di Eksperimen 1. Nilai yang tidak bisa dipercaya berasal dari cara video direkam dan cara benda disegmentasi:

| Masalah | Bukti | Dampak |
|---------|-------|--------|
| Tidak ada benda di video | Jarak benda sekitar 700 cm padahal orang di 170 - 340 cm. Kotak benda jatuh pada orang yang duduk di latar belakang | Ukuran benda tidak bermakna |
| Jarak terlalu jauh untuk akurasi kedalaman | Orang mulai dari 343 cm. Di jarak ini 1 px error disparity sekitar 5,4 cm kedalaman | Error kedalaman besar |
| Orang tidak muat di field of view hasil rectify | Tinggi terlihat sekitar 0,54 x Z, jadi orang 169 cm tidak lagi muat saat lebih dekat dari sekitar 3,1 m. Ini sesuai dengan tinggi yang jatuh saat orang mendekat dan 13 frame yang ditandai | Frame tinggi yang valid sedikit, tinggi terukur terlalu kecil |
| Mask orang tidak lengkap | Tinggi 117 cm, ada lubang besar di disparity pada jaket dan celana gelap | Tinggi terukur terlalu kecil |
| Klip berjalan, orang menyamping | Orang berjalan ke arah kamera (343 ke 172 cm) dan menyamping di awal. Kamera tidak tersinkron hardware dan laju rekam hanya sekitar 10,5 fps | Tinggi berubah sesuai pose dan jarak, frame valid sedikit, disparity terganggu gerakan |
| Disparity belum di-tuning | Ada lubang dan speckle di peta disparity | Nilai tidak stabil |

Penyebab lain yang mungkin ikut membuat tinggi terukur terlalu kecil: bidang lantai RANSAC yang keliru, dan rambut keriting gelap yang memberi disparity lemah di puncak kepala.

**Kesimpulan Eksperimen 1.** Kalibrasi (RMS 0,33 / 0,33 / 0,53 px) dan rectification (median selisih baris 74,65 px turun ke 0,60 px) memenuhi target. Pengukurannya yang belum, dan penyebabnya kondisi eksperimen (tidak ada benda, orang bergerak, jarak dan field of view tidak cocok), bukan geometri stereonya. Kondisi ini diperbaiki di Eksperimen 2.

---

## Rencana Eksperimen 2

Eksperimen 2 direkam ulang dengan kondisi yang sudah diperbaiki. Karena rekaman baru ini belum dilakukan, angkanya tidak dimasukkan ke README ini. Yang dicantumkan di sini adalah rancangan, target keberhasilan, dan perkiraan error dari teori supaya hasil nanti bisa langsung dibandingkan.

### Rancangan Rekaman

Orang berdiri diam, kamera tidak digeser sejak kalibrasi, dan jarak ditandai di lantai lalu diukur dengan meteran.

| Rekaman | Jarak | Tujuan | Keluaran yang valid |
|---------|-------|--------|----------------------|
| 2A | 2,0 m dan 2,5 m | Akurasi jarak dan ukuran benda (error kedalaman kecil) | Jarak ke orang dan benda, panjang/lebar/tinggi benda. Tinggi orang tidak valid dengan `--alpha 0` karena kepala atau kaki keluar frame |
| 2B | 3,3 - 3,5 m (atau lebih dekat dengan `--alpha 1.0` kalau seluruh badan muat) | Tinggi orang | Tinggi orang |

### Perkiraan Error dari Teori (untuk pembanding)

Dengan f = 2003 px dan B = 108,73 mm, error disparity 1 px menghasilkan error jarak sekitar:

| Jarak | Error jarak per 1 px disparity | Error relatif |
|-------|--------------------------------|---------------|
| 2,0 m | sekitar 1,8 cm | sekitar 0,9% |
| 2,5 m | sekitar 2,9 cm | sekitar 1,1% |
| 3,4 m | sekitar 5,3 cm | sekitar 1,6% |

### Target Keberhasilan

| Besaran | Target |
|---------|--------|
| RMS kalibrasi (kiri, kanan, stereo) | semua di bawah 0,5 px |
| Median selisih baris setelah rectification | di bawah 1 px |
| Baseline hasil kalibrasi vs penggaris | selisih maksimal 5 mm |
| Jarak ke orang dan benda | error relatif di bawah 5% |
| Tinggi orang | error relatif di bawah 5% |
| Panjang, lebar, tinggi benda | error relatif di bawah 10% |

### Langkah Perbaikan yang Dilakukan

1. **Jarak:** berdiri diam di 2,0 m dan 2,5 m, tandai posisinya di lantai, dan ukur jaraknya dengan meteran. Evaluasi rekaman ini dengan `measure.py` dan `evaluate.py` terhadap jarak dari meteran.
2. **Seluruh badan masuk frame (tes tinggi):** field of view hasil rectify membatasi tes tinggi ke sekitar 3,3 - 3,5 m dengan `--alpha 0`. Kalibrasi ulang dengan `--alpha 1.0` (gambar kalibrasi yang sama bisa dipakai lagi) untuk mempertahankan lebih banyak field of view, lalu cek `rectified_proof.png` untuk memastikan kepala dan kaki masuk.
3. **Rekam dengan benda:** Eksperimen 1 tidak ada benda yang dipegang. Pegang benda di depan dada, sisi terpanjang menghadap kamera, tidak tertutup tangan, bertekstur, dan tidak mengilap. Pilih ROI benda **tepat pada benda** di frame pertama.
4. **Berdiri diam:** tegak menghadap kamera minimal 5 detik. Karena kamera tidak tersinkron, gerakan sekecil apa pun merusak disparity.
5. **Baju bertekstur dan latar polos:** hindari baju hitam polos, sisakan minimal 1 m ruang kosong di belakang subjek.
6. **Tuning disparity:** gunakan trackbar "Tuning SGBM" sampai orang dan benda terisi penuh, lalu jalankan `measure.py --scale 1.0` untuk hasil akhir.
7. **Ground truth:** ukur tinggi badan (catat pakai atau tanpa sepatu), panjang, lebar, dan tinggi benda, serta jarak, segera setelah merekam. Isi `ground_truth.json` (hanya key yang berlaku untuk rekaman itu) sebelum menjalankan `evaluate.py`.
8. **Pemasangan:** pasang kedua kamera sesejajar mungkin untuk mengurangi zoom rectification, dan ukur jarak antar lensa dengan penggaris untuk mencocokkan baseline.
9. **Opsional:** tambah 10 sampai 15 pasang gambar kalibrasi supaya RMS stereo turun di bawah 0,5 px.

---

## Keterbatasan
* Benda hanya terlihat dari satu sisi, sehingga panjang, lebar, dan tinggi adalah dimensi yang terlihat dari kamera. Ketebalan di belakang benda tidak bisa diukur.
* Akurasi turun di jarak jauh (error kedalaman tumbuh dengan kuadrat jarak), sementara jarak dekat tidak memuat seluruh badan di field of view hasil rectify yang sempit.
* Permukaan yang benar-benar polos sulit dicocokkan oleh algoritma disparity.
* Resolusi video harus sama dengan resolusi saat kalibrasi.
* Dua kamera USB tidak tersinkron secara hardware, jadi subjek harus diam.
* Laju rekam efektif sekitar 10,5 fps (162 dan 167 frame dalam sekitar 15,7 detik), dibatasi oleh decoding dua stream 1080p dan penulisan video 3840x1080. `record_video.py` menyimpan fps hasil estimasi sebelum merekam (sekitar 26 - 30 fps) di header file, jadi video tersimpan terputar sekitar 2,5 sampai 3 kali terlalu cepat. Setiap frame tetap valid untuk pengukuran.

---

## Troubleshooting

| Masalah | Solusi |
|---------|--------|
| Kamera tidak ditemukan, atau salah satu dari dua kamera tidak bisa dibuka | Tutup aplikasi lain yang memakai kamera (Zoom, OBS, aplikasi Camera), pakai dua port USB berbeda tanpa hub, cabut lalu colok lagi. Jalankan `cek_kamera.py` untuk melihat indeks mana yang memberi resolusi berapa |
| Kamera yang terbuka salah (webcam laptop atau kamera virtual) | Ubah `DUAL_INDICES` di `camera.py` |
| Resolusi bukan 3840x1080 | Periksa kabel dan port USB, dan pastikan kedua kamera mendukung MJPG di 1920x1080 |
| `TypeError: open_camera() takes from 0 to 3 positional arguments but 4 were given` | `camera.py` kamu versi lama. Pakai versi di mana `open_camera`, `open_dual`, dan `_open_one` menerima argumen `fps` |
| `error: the following arguments are required: --video` | Jalankan `python measure.py --video video_stereo.mp4` dari terminal. Tombol Run/Debug editor tidak mengirim argumen |
| `ERROR: File video tidak ditemukan: video_stereo.mp4` | Terminal tidak berada di folder yang sama dengan videonya. Pindah ke folder proyek dulu (`cd`), atau tulis path lengkap videonya |
| RMS kalibrasi di atas 1 px | Ulangi pengambilan gambar: papan lebih datar, gambar lebih tajam, variasi pose lebih banyak |
| Peringatan "Kiri/kanan tertukar" | Ditangani otomatis oleh `calibrate.py` (parameter `swap`) |
| Peringatan rectification memperbesar gambar lebih dari 30% | Jalankan `python calibrate.py --alpha 1.0`, dan pasang kamera lebih sejajar |
| Baseline tidak cocok dengan penggaris | Ukur ulang kotak yang dicetak dan perbaiki `SQUARE_SIZE_MM` di `utils.py` |
| Semua ukuran meleset ke arah yang sama | Ukur ulang kotak yang dicetak dan perbaiki `SQUARE_SIZE_MM` di `utils.py` |
| Rata-rata error evaluasi besar sekali (ratusan persen) | Cek `ground_truth.json`: hapus key yang tidak punya nilai asli sungguhan, dan pastikan ROI benda dipilih tepat pada benda |
| Tinggi orang jatuh atau frame ditandai saat orang dekat | Kepala atau kaki di luar frame rectify. Mundur atau pakai `--alpha 1.0`, dan cek `rectified_proof.png` |
| Video tersimpan terputar terlalu cepat | fps di header file hanya estimasi (lihat Keterbatasan). Pengukuran per frame tidak terpengaruh |
| Segmentasi sering gagal | Pakai latar polos, cahaya cukup, atau `--manual` |
| Disparity noisy | Pakai baju bertekstur, tambah cahaya, diam total, atur trackbar SGBM |
