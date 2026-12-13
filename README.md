# SPK Siswa Berprestasi - Metode SAW

Dataset: StudentPerformanceFactors.csv (6.607 siswa = 6.607 alternatif)

## Menjalankan
    pip install -r requirements.txt
    streamlit run app.py          # aplikasi web (tabel bobot bisa diedit)
    python saw_core.py StudentPerformanceFactors.csv --top 10 --out hasil.csv   # versi terminal

Letakkan StudentPerformanceFactors.csv satu folder dengan app.py (atau unggah lewat panel kiri).

## Kriteria bawaan (bisa diubah di aplikasi)
| Kode | Kriteria | Tipe | Bobot |
|---|---|---|---|
| C1 | Exam_Score | benefit | 0.25 |
| C2 | Previous_Scores | benefit | 0.20 |
| C3 | Hours_Studied | benefit | 0.15 |
| C4 | Attendance | benefit | 0.15 |
| C5 | Motivation_Level (Low=1, Medium=2, High=3) | benefit | 0.10 |
| C6 | Tutoring_Sessions | benefit | 0.05 |
| C7 | Physical_Activity | benefit | 0.05 |
| C8 | Distance_from_Home (Near=1, Moderate=2, Far=3) | cost | 0.05 |

Bobot ini asumsi saya untuk kasus "memilih siswa berprestasi"; sesuaikan dengan bobot dari soal/dosen.

## Rumus
- benefit: r = x / max(x)   cost: r = min(x) / x
- V = sum(w * r), ranking dari V terbesar

## Penanganan data
- Nilai kosong (Teacher_Quality, Parental_Education_Level, Distance_from_Home) diisi modus.
- 1 data Exam_Score = 101 dibatasi menjadi 100.
- Gender dan School_Type (nominal) dipakai sebagai filter, bukan kriteria.
