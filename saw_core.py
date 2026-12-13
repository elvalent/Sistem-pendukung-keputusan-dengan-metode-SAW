"""
SPK metode SAW (Simple Additive Weighting) untuk dataset StudentPerformanceFactors.csv

Alternatif : setiap baris siswa (ID dibuat otomatis: S0001, S0002, ...)
Kriteria   : kolom yang dipilih pengguna (tipe benefit / cost + bobot)

Langkah SAW
  1. Matriks keputusan X (kolom kategori diubah ke skala angka)
  2. Normalisasi    benefit : r = x / max(x)
                    cost    : r = min(x) / x
  3. Preferensi     V_i = sum_j ( w_j * r_ij )      (bobot dinormalkan, total = 1)
  4. Ranking        urut V_i dari terbesar
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- konfigurasi data
# Kolom kategori -> skala angka (makin besar = makin "tinggi/baik" menurut urutan kategorinya)
ORDINAL_MAPS: dict[str, dict[str, int]] = {
    "Parental_Involvement": {"Low": 1, "Medium": 2, "High": 3},
    "Access_to_Resources": {"Low": 1, "Medium": 2, "High": 3},
    "Motivation_Level": {"Low": 1, "Medium": 2, "High": 3},
    "Family_Income": {"Low": 1, "Medium": 2, "High": 3},
    "Teacher_Quality": {"Low": 1, "Medium": 2, "High": 3},
    "Peer_Influence": {"Negative": 1, "Neutral": 2, "Positive": 3},
    "Parental_Education_Level": {"High School": 1, "College": 2, "Postgraduate": 3},
    "Distance_from_Home": {"Near": 1, "Moderate": 2, "Far": 3},
    "Extracurricular_Activities": {"No": 1, "Yes": 2},
    "Internet_Access": {"No": 1, "Yes": 2},
    "Learning_Disabilities": {"No": 1, "Yes": 2},
}
NUMERIC_COLS = [
    "Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
    "Tutoring_Sessions", "Physical_Activity", "Exam_Score",
]
CRITERIA_CANDIDATES = NUMERIC_COLS + list(ORDINAL_MAPS)   # kolom yang boleh jadi kriteria
FILTER_COLS = ["Gender", "School_Type"]                    # kolom nominal: hanya untuk filter

# Kriteria bawaan (bisa diubah di aplikasi). Total bobot = 1.00
DEFAULT_CRITERIA = [
    # kolom,              tipe,      bobot
    ("Exam_Score",        "benefit", 0.25),
    ("Previous_Scores",   "benefit", 0.20),
    ("Hours_Studied",     "benefit", 0.15),
    ("Attendance",        "benefit", 0.15),
    ("Motivation_Level",  "benefit", 0.10),
    ("Tutoring_Sessions", "benefit", 0.05),
    ("Physical_Activity", "benefit", 0.05),
    ("Distance_from_Home", "cost",   0.05),
]

LABEL_ID = {
    "Hours_Studied": "Jam belajar / minggu",
    "Attendance": "Kehadiran (%)",
    "Sleep_Hours": "Jam tidur / hari",
    "Previous_Scores": "Nilai sebelumnya",
    "Tutoring_Sessions": "Sesi bimbingan / bulan",
    "Physical_Activity": "Aktivitas fisik (jam/minggu)",
    "Exam_Score": "Nilai ujian akhir",
    "Parental_Involvement": "Keterlibatan orang tua",
    "Access_to_Resources": "Akses sumber belajar",
    "Motivation_Level": "Tingkat motivasi",
    "Family_Income": "Pendapatan keluarga",
    "Teacher_Quality": "Kualitas guru",
    "Peer_Influence": "Pengaruh teman",
    "Parental_Education_Level": "Pendidikan orang tua",
    "Distance_from_Home": "Jarak rumah ke sekolah",
    "Extracurricular_Activities": "Kegiatan ekstrakurikuler",
    "Internet_Access": "Akses internet",
    "Learning_Disabilities": "Kesulitan belajar",
}


# ---------------------------------------------------------------- data
def load_data(source, impute: bool = True, clip_score: bool = True) -> pd.DataFrame:
    """Baca CSV, buat ID siswa, tangani nilai kosong & nilai di luar rentang."""
    df = pd.read_csv(source)
    missing = [c for c in NUMERIC_COLS + list(ORDINAL_MAPS) if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom tidak ditemukan di CSV: {', '.join(missing)}")
    if impute:  # kolom kategori yang kosong diisi modus (nilai paling sering muncul)
        for c in df.columns:
            if df[c].isna().any():
                if c in NUMERIC_COLS:
                    df[c] = df[c].fillna(df[c].median())
                else:
                    df[c] = df[c].fillna(df[c].mode().iloc[0])
    if clip_score:  # nilai ujian > 100 dianggap salah input
        df["Exam_Score"] = df["Exam_Score"].clip(upper=100)
    df.insert(0, "ID", [f"S{i:04d}" for i in range(1, len(df) + 1)])
    return df


def decision_matrix(df: pd.DataFrame, criteria: list[str]) -> pd.DataFrame:
    """Matriks keputusan X: semua kriteria dalam bentuk angka."""
    X = pd.DataFrame(index=df.index)
    for c in criteria:
        if c in ORDINAL_MAPS:
            X[c] = df[c].map(ORDINAL_MAPS[c])
        else:
            X[c] = pd.to_numeric(df[c], errors="coerce")
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Ada nilai kosong/tidak valid pada kriteria: {', '.join(bad)} "
                         "(aktifkan pengisian nilai kosong)")
    return X.astype(float)


# ---------------------------------------------------------------- SAW
def normalize(X: pd.DataFrame, types: dict[str, str]) -> pd.DataFrame:
    """Normalisasi SAW. benefit: x/max ; cost: min/x."""
    R = pd.DataFrame(index=X.index, columns=X.columns, dtype=float)
    for c in X.columns:
        col = X[c]
        if types[c] == "benefit":
            mx = col.max()
            R[c] = col / mx if mx != 0 else 0.0
        elif types[c] == "cost":
            mn = col.min()
            if mn == 0:   # hindari bagi nol: nilai 0 = terbaik (1), lainnya 0
                R[c] = (col == 0).astype(float)
            else:
                R[c] = mn / col
        else:
            raise ValueError(f"Tipe kriteria '{c}' harus 'benefit' atau 'cost'")
    return R


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = float(sum(weights.values()))
    if total <= 0:
        raise ValueError("Total bobot harus lebih dari 0")
    return {k: v / total for k, v in weights.items()}


def run_saw(df: pd.DataFrame, criteria: list[tuple[str, str, float]]):
    """
    criteria: [(kolom, 'benefit'|'cost', bobot), ...]
    return  : dict berisi X (matriks keputusan), R (normalisasi), W (bobot dinormalkan), hasil (ranking)
    """
    if not criteria:
        raise ValueError("Pilih minimal satu kriteria")
    cols = [c[0] for c in criteria]
    if len(set(cols)) != len(cols):
        raise ValueError("Ada kriteria yang dipilih dua kali")
    types = {c: t for c, t, _ in criteria}
    W = normalize_weights({c: w for c, _, w in criteria})

    X = decision_matrix(df, cols)
    R = normalize(X, types)
    V = sum(R[c] * W[c] for c in cols)

    hasil = df[["ID"]].copy()
    for c in cols:
        hasil[c] = df[c]
    hasil["Preferensi (V)"] = V
    hasil["Ranking"] = hasil["Preferensi (V)"].rank(method="min", ascending=False).astype(int)
    hasil = hasil.sort_values(["Ranking", "ID"]).reset_index(drop=True)
    return {"X": X, "R": R, "W": W, "types": types, "hasil": hasil}


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="SPK metode SAW - Student Performance Factors")
    ap.add_argument("csv", help="path file StudentPerformanceFactors.csv")
    ap.add_argument("--top", type=int, default=10, help="jumlah siswa teratas yang ditampilkan")
    ap.add_argument("--out", help="simpan seluruh ranking ke file CSV ini")
    ap.add_argument("--criteria", help='JSON: [["Exam_Score","benefit",0.25], ...] (default: bawaan)')
    a = ap.parse_args(argv)

    crit = json.loads(a.criteria) if a.criteria else DEFAULT_CRITERIA
    df = load_data(a.csv)
    res = run_saw(df, [tuple(c) for c in crit])

    print(f"Jumlah alternatif (siswa): {len(df)}")
    print("\nKriteria, tipe, dan bobot (setelah dinormalkan):")
    for c, t, _ in crit:
        print(f"  {c:<22} {t:<8} {res['W'][c]:.4f}")
    print(f"\n{a.top} siswa teratas:")
    print(res["hasil"].head(a.top).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if a.out:
        res["hasil"].to_csv(a.out, index=False)
        print(f"\nRanking lengkap disimpan: {a.out}")


if __name__ == "__main__":
    sys.exit(main())
