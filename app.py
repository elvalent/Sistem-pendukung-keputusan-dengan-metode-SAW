"""
Aplikasi SPK metode SAW - Student Performance Factors
Jalankan:  streamlit run app.py
"""
import os

import pandas as pd
import streamlit as st

from saw_core import (CRITERIA_CANDIDATES, DEFAULT_CRITERIA, FILTER_COLS, LABEL_ID,
                      ORDINAL_MAPS, load_data, run_saw)

st.set_page_config(page_title="SPK SAW - Student Performance", layout="wide")

DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "StudentPerformanceFactors.csv")


@st.cache_data(show_spinner=False)
def get_data(raw: bytes | None, impute: bool, clip: bool) -> pd.DataFrame:
    import io
    src = io.BytesIO(raw) if raw is not None else DEFAULT_CSV
    return load_data(src, impute=impute, clip_score=clip)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Pengaturan")
up = st.sidebar.file_uploader("File CSV data siswa", type="csv")
raw = up.getvalue() if up else None
if raw is None and not os.path.exists(DEFAULT_CSV):
    st.title("SPK Siswa Berprestasi - Metode SAW")
    st.info("Unggah file StudentPerformanceFactors.csv di panel kiri, atau letakkan file itu satu folder dengan app.py.")
    st.stop()

impute = st.sidebar.checkbox("Isi nilai kosong (modus / median)", value=True,
                             help="Teacher_Quality, Parental_Education_Level, dan Distance_from_Home memiliki nilai kosong.")
clip = st.sidebar.checkbox("Batasi Exam_Score maksimal 100", value=True,
                           help="Ada 1 data dengan Exam_Score 101 (di luar skala).")
try:
    df_all = get_data(raw, impute, clip)
except Exception as e:  # noqa: BLE001
    st.error(f"Gagal membaca data: {e}")
    st.stop()

df = df_all
with st.sidebar.expander("Filter alternatif (opsional)"):
    for col in FILTER_COLS:
        if col in df.columns:
            pilih = st.multiselect(col, sorted(df[col].dropna().unique()), default=sorted(df[col].dropna().unique()))
            df = df[df[col].isin(pilih)]
top_n = st.sidebar.slider("Tampilkan peringkat teratas", 5, 100, 20, step=5)

# ------------------------------------------------------------------ header
st.title("Sistem Pendukung Keputusan - Siswa Berprestasi")
st.caption("Metode SAW (Simple Additive Weighting) · dataset Student Performance Factors · "
           f"{len(df_all):,} alternatif (siswa)".replace(",", "."))

# ------------------------------------------------------------------ kriteria
st.subheader("1. Kriteria, tipe, dan bobot")
default_map = {c: (t, w) for c, t, w in DEFAULT_CRITERIA}
order = [c for c, _, _ in DEFAULT_CRITERIA] + [c for c in CRITERIA_CANDIDATES if c not in default_map]
tbl = pd.DataFrame({
    "Pakai": [c in default_map for c in order],
    "Kolom": order,
    "Keterangan": [LABEL_ID.get(c, c) for c in order],
    "Tipe": [default_map[c][0] if c in default_map else "benefit" for c in order],
    "Bobot": [default_map[c][1] if c in default_map else 0.0 for c in order],
})
edited = st.data_editor(
    tbl, hide_index=True, use_container_width=True, key="kriteria",
    column_config={
        "Pakai": st.column_config.CheckboxColumn("Pakai", width="small"),
        "Kolom": st.column_config.TextColumn("Kolom", disabled=True),
        "Keterangan": st.column_config.TextColumn("Keterangan", disabled=True),
        "Tipe": st.column_config.SelectboxColumn("Tipe", options=["benefit", "cost"], required=True),
        "Bobot": st.column_config.NumberColumn("Bobot", min_value=0.0, max_value=1.0, step=0.01, format="%.2f"),
    },
)
dipakai = edited[edited["Pakai"]]
total = float(dipakai["Bobot"].sum())
c1, c2 = st.columns([1, 3])
c1.metric("Total bobot", f"{total:.2f}")
if abs(total - 1) > 1e-9:
    c2.warning("Total bobot tidak sama dengan 1. Bobot dinormalkan otomatis (bobot / total) saat dihitung.")
else:
    c2.success("Total bobot = 1.00")
st.caption("benefit = makin besar makin baik · cost = makin kecil makin baik. "
           "Kolom kategori diubah ke skala angka: " +
           "; ".join(f"{k}: {', '.join(f'{a}={b}' for a, b in v.items())}" for k, v in list(ORDINAL_MAPS.items())[:3]) + " dst.")

if dipakai.empty or total <= 0:
    st.error("Pilih minimal satu kriteria dengan bobot lebih dari 0.")
    st.stop()
if df.empty:
    st.error("Tidak ada alternatif setelah filter.")
    st.stop()

criteria = [(r.Kolom, r.Tipe, float(r.Bobot)) for r in dipakai.itertuples() if r.Bobot > 0]
try:
    res = run_saw(df, criteria)
except Exception as e:  # noqa: BLE001
    st.error(str(e))
    st.stop()
hasil, X, R, W = res["hasil"], res["X"], res["R"], res["W"]
kode = {c: f"C{i}" for i, (c, _, _) in enumerate(criteria, 1)}

# ------------------------------------------------------------------ hasil
st.subheader("2. Hasil perhitungan")
tab_rank, tab_x, tab_r, tab_hitung, tab_info = st.tabs(
    ["Ranking", "Matriks keputusan (X)", "Normalisasi (R)", "Contoh perhitungan", "Tentang SAW"])

with tab_rank:
    best = hasil.iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Peringkat 1", best["ID"])
    m2.metric("Nilai preferensi (V)", f"{best['Preferensi (V)']:.4f}")
    m3.metric("Jumlah alternatif dihitung", f"{len(hasil):,}".replace(",", "."))
    st.dataframe(
        hasil.head(top_n), hide_index=True, use_container_width=True,
        column_config={
            "Preferensi (V)": st.column_config.ProgressColumn("Preferensi (V)", min_value=0.0, max_value=1.0, format="%.4f"),
            "Ranking": st.column_config.NumberColumn("Ranking", width="small"),
        })
    st.bar_chart(hasil.head(10), x="ID", y="Preferensi (V)", horizontal=True, sort="-Preferensi (V)")
    st.download_button("Unduh ranking lengkap (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_ranking_saw.csv", mime="text/csv")

with tab_x:
    st.write("Matriks keputusan: nilai tiap alternatif pada tiap kriteria (kolom kategori sudah berupa angka).")
    show = X.copy()
    show.columns = [f"{kode[c]} {c}" for c in show.columns]
    show.insert(0, "ID", df["ID"].values)
    st.dataframe(show.head(200), hide_index=True, use_container_width=True)
    st.caption("Menampilkan 200 baris pertama.")

with tab_r:
    st.write("Matriks ternormalisasi R: benefit = x / max, cost = min / x.")
    shown = R.copy()
    shown.columns = [f"{kode[c]} {c}" for c in shown.columns]
    shown.insert(0, "ID", df["ID"].values)
    st.dataframe(shown.head(200).style.format({c: "{:.4f}" for c in shown.columns if c != "ID"}),
                 hide_index=True, use_container_width=True)
    st.caption("Menampilkan 200 baris pertama.")

with tab_hitung:
    pilih_id = st.selectbox("Pilih siswa", hasil["ID"].head(top_n).tolist())
    idx = df.index[df["ID"] == pilih_id][0]
    rows = []
    for c, t, _ in criteria:
        x = X.at[idx, c]
        ref = X[c].max() if t == "benefit" else X[c].min()
        rumus = f"{x:g} / {ref:g}" if t == "benefit" else f"{ref:g} / {x:g}"
        r = R.at[idx, c]
        rows.append({"Kriteria": f"{kode[c]} {c}", "Tipe": t, "x": x, "Rumus normalisasi": rumus,
                     "r": round(r, 4), "Bobot (w)": round(W[c], 4), "w x r": round(W[c] * r, 4)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    v = sum(W[c] * R.at[idx, c] for c, _, _ in criteria)
    st.markdown(f"**V({pilih_id}) = Σ (w × r) = {v:.4f}** · ranking **{int(hasil.loc[hasil['ID'] == pilih_id, 'Ranking'].iloc[0])}**")

with tab_info:
    st.markdown("""
**Simple Additive Weighting (SAW)** menjumlahkan nilai ternormalisasi tiap kriteria yang dikalikan bobotnya.

1. **Matriks keputusan X**: nilai tiap alternatif (siswa) pada tiap kriteria.
2. **Normalisasi**
   - benefit: `r = x / max(x)`
   - cost: `r = min(x) / x`
3. **Preferensi**: `V = w1·r1 + w2·r2 + ... + wn·rn` (total bobot = 1)
4. **Ranking**: alternatif dengan V terbesar adalah yang terbaik.

Catatan data: kolom kategori diberi skala angka berdasarkan urutan kategorinya (misal Low=1, Medium=2, High=3).
Kolom Gender dan School_Type bersifat nominal sehingga dipakai sebagai filter, bukan kriteria.
""")
