"""
evaluate.py - Bandingkan hasil program dengan ukuran asli (ground truth).

Cara jalan:
    python evaluate.py
    python evaluate.py --csv hasil_pengukuran.csv --gt ground_truth.json --out hasil_evaluasi.txt

Isi ground_truth.json (dalam cm; hapus baris yang tidak kamu punya):
    {
      "tinggi_orang": 170.0,   # ukur dengan meteran, berdiri tegak tanpa sepatu/dengan sepatu (catat!)
      "panjang_obj": 25.0,     # sisi TERPANJANG objek yang tampak kamera
      "lebar_obj": 7.0,        # sisi TERPENDEK yang tampak kamera
      "tinggi_obj": 25.0,      # ukuran vertikal objek saat dipegang (botol berdiri = tingginya)
      "jarak_orang": 200.0,    # (opsional) jarak kamera-ke-badan yang diukur dengan meteran
      "jarak_obj": 180.0       # (opsional)
    }
"""

import os
import csv
import json
import argparse
import numpy as np

from utils import CALIB_FILE, MAX_RELIABLE_DISTANCE_CM, summarize

UKURAN = ["tinggi_orang", "panjang_obj", "lebar_obj", "tinggi_obj"]
JARAK = ["jarak_orang", "jarak_obj"]


def parse_args():
    p = argparse.ArgumentParser(description="Evaluasi hasil pengukuran.")
    p.add_argument("--csv", default="hasil_pengukuran.csv")
    p.add_argument("--gt", default="ground_truth.json")
    p.add_argument("--calib", default=CALIB_FILE)
    p.add_argument("--out", default="hasil_evaluasi.txt")
    return p.parse_args()


def read_csv(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"CSV '{path}' tidak ditemukan. Jalankan measure.py dulu.")
    cols = {}
    n_rows = 0
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            for k, v in row.items():
                try:
                    cols.setdefault(k, []).append(float(v) if v not in ("", None) else None)
                except ValueError:
                    cols.setdefault(k, []).append(None)
    if n_rows == 0:
        raise ValueError("CSV kosong (tidak ada frame yang berhasil diukur).")
    return cols, n_rows


def read_gt(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"'{path}' tidak ditemukan. Buat file ground_truth.json (lihat contoh).")
    with open(path, encoding="utf-8") as f:
        gt = json.load(f)
    return {k: float(v) for k, v in gt.items() if not k.startswith("_") and v is not None}


def main():
    args = parse_args()
    cols, n_rows = read_csv(args.csv)
    gt = read_gt(args.gt)

    lines = []
    out = lines.append
    out("=" * 78)
    out("EVALUASI PENGUKURAN STEREO CAMERA")
    out("=" * 78)
    out(f"Jumlah frame diukur: {n_rows}")
    out("")
    hdr = f"{'Ukuran':<14}{'Estimasi':>10}{'Asli':>9}{'Err abs':>10}{'Err rel':>10}{'Std':>8}{'n valid':>9}"
    out(hdr)
    out(f"{'':<14}{'(cm)':>10}{'(cm)':>9}{'(cm)':>10}{'(%)':>10}{'(cm)':>8}{'':>9}")
    out("-" * len(hdr))

    rel_errors, stats = {}, {}
    for key in UKURAN + JARAK:
        if key not in gt:
            continue
        st = summarize(cols.get(key, []))
        stats[key] = st
        if st["n"] == 0:
            out(f"{key:<14}{'-':>10}{gt[key]:>9.1f}{'-':>10}{'-':>10}{'-':>8}{0:>9}   (tidak ada data valid)")
            continue
        est = st["median"]
        err = est - gt[key]
        rel = err / gt[key] * 100.0
        rel_errors[key] = rel
        out(f"{key:<14}{est:>10.1f}{gt[key]:>9.1f}{err:>+10.1f}{rel:>+9.1f}%{st['std']:>8.2f}{st['n']:>9}")
    out("")
    if rel_errors:
        mae = np.mean([abs(v) for v in rel_errors.values()])
        out(f"Rata-rata |error relatif|: {mae:.1f}%")
    else:
        out("Tidak ada ukuran yang bisa dibandingkan (cek nama kunci di ground_truth.json).")
    out("(Estimasi = median setelah outlier dibuang dengan aturan IQR; error = estimasi - asli.)")

    # ----------------- analisis otomatis sumber error -----------------
    out("")
    out("ANALISIS KEMUNGKINAN SUMBER ERROR")
    out("-" * 78)
    notes = []

    if os.path.isfile(args.calib):
        c = np.load(args.calib)
        rms = float(c["rms_stereo"]) if "rms_stereo" in c.files else None
        if rms is not None:
            if rms > 1.0:
                notes.append(f"KALIBRASI: RMS stereo {rms:.2f} px (> 1 px) -> kalibrasi kurang baik, ini sumber "
                             "error utama yang mungkin. Ulangi capture dengan variasi pose lebih banyak.")
            elif rms > 0.5:
                notes.append(f"KALIBRASI: RMS stereo {rms:.2f} px (cukup). Error sistematis kecil mungkin dari sini.")
            else:
                notes.append(f"KALIBRASI: RMS stereo {rms:.2f} px (baik); kalibrasi bukan penyebab utama.")
    else:
        notes.append("KALIBRASI: calib.npz tidak ditemukan, RMS tidak bisa dinilai.")

    for key in ("jarak_orang", "jarak_obj"):
        st = summarize(cols.get(key, []))
        if st["n"] and st["median"] > MAX_RELIABLE_DISTANCE_CM:
            notes.append(f"JARAK TERLALU JAUH: {key} median {st['median']:.0f} cm (> {MAX_RELIABLE_DISTANCE_CM:.0f} cm). "
                         "Error kedalaman tumbuh sebanding Z^2; dekatkan ke 1-2.5 m.")
        elif st["n"] and st["median"] > 250:
            notes.append(f"JARAK: {key} median {st['median']:.0f} cm cukup jauh; error disparity mulai terasa.")

    noisy = [k for k in UKURAN if k in stats and stats[k]["n"] and stats[k]["median"] > 0
             and stats[k]["std"] / stats[k]["median"] > 0.04]
    if noisy:
        notes.append("DISPARITY NOISE: simpangan antar frame > 4% pada " + ", ".join(noisy) +
                     ". Naikkan blockSize/uniqueness, pakai latar & pakaian bertekstur, atau tambah pencahayaan.")

    total = n_rows
    for key in UKURAN:
        if key in stats and stats[key]["n"] < 0.6 * total:
            valid = len([v for v in cols.get(key, []) if v is not None])
            notes.append(f"SEGMENTASI/DISPARITY: {key} hanya valid di {valid} dari {total} frame "
                         "-> segmentasi sering gagal; periksa ROI, background polos, atau gunakan --manual.")

    if "terpotong" in cols:
        cl = sum(1 for v in cols["terpotong"] if v)
        if cl / total > 0.1:
            notes.append(f"KEPALA/KAKI TERPOTONG: {cl} dari {total} frame; mundur agar seluruh tubuh masuk frame.")

    if len(rel_errors) >= 3:
        vals = list(rel_errors.values())
        if (all(v > 0 for v in vals) or all(v < 0 for v in vals)) and np.mean(np.abs(vals)) > 3:
            notes.append("BIAS SKALA: semua ukuran meleset ke arah yang sama -> curigai skala kalibrasi "
                         "(SQUARE_SIZE_MM di utils.py harus sama persis dengan ukuran kotak hasil cetak; "
                         "ukur ulang dengan penggaris).")

    if "tinggi_orang" in rel_errors and rel_errors["tinggi_orang"] < -3:
        notes.append("TINGGI ORANG terlalu kecil: kemungkinan ujung kepala/rambut tidak punya disparity "
                     "(rambut hitam/polos) atau kaki terhitung lebih tinggi dari lantai.")
    for key in ("panjang_obj", "lebar_obj", "tinggi_obj"):
        if key in rel_errors and abs(rel_errors[key]) > 10:
            notes.append(f"{key.upper()} meleset > 10%: objek kecil sangat sensitif terhadap tepi mask "
                         "(1-2 piksel meleset = beberapa mm-cm) dan resolusi; segmentasi objek mungkin kurang presisi "
                         "atau objek tertutup tangan.")
    notes.append("RESOLUSI: pengukuran dilakukan pada gambar yang diperkecil (default 960 px lebar) demi kecepatan; "
                 "jalankan measure.py dengan --scale 1.0 untuk akurasi lebih tinggi (lebih lambat).")

    for n in notes:
        out("- " + n)
    out("")

    text = "\n".join(lines)
    print(text)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nDisimpan ke {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"ERROR: {e}")
