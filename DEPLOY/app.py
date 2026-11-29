from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Risiko Kredit", page_icon="💳", layout="centered")


@st.cache_resource
def muat_model():
    # Path dihitung dari lokasi app.py, jadi tetap benar walau app.py ada di subfolder
    folder = Path(__file__).parent
    model = joblib.load(folder / "model_risiko_kredit.joblib")
    kolom = joblib.load(folder / "kolom_fitur.joblib")
    return model, kolom


model, kolom_fitur = muat_model()

# Pilihan ditampilkan dalam Inggris + Indonesia. Nilai di sebelah kiri (kunci)
# tetap memakai istilah Inggris karena itulah yang dipelajari model.
PILIHAN_RUMAH = {
    "RENT": "RENT (Sewa / kontrak)",
    "OWN": "OWN (Milik sendiri)",
    "MORTGAGE": "MORTGAGE (Rumah masih dicicil / KPR)",
    "OTHER": "OTHER (Lainnya)",
}
PILIHAN_TUJUAN = {
    "EDUCATION": "EDUCATION (Pendidikan)",
    "MEDICAL": "MEDICAL (Kesehatan / biaya medis)",
    "VENTURE": "VENTURE (Modal usaha)",
    "PERSONAL": "PERSONAL (Keperluan pribadi)",
    "HOMEIMPROVEMENT": "HOMEIMPROVEMENT (Renovasi rumah)",
    "DEBTCONSOLIDATION": "DEBTCONSOLIDATION (Penggabungan / pelunasan utang)",
}
PILIHAN_GRADE = {
    "A": "A (Terbaik)",
    "B": "B (Baik)",
    "C": "C (Cukup)",
    "D": "D (Kurang)",
    "E": "E (Buruk)",
    "F": "F (Sangat buruk)",
    "G": "G (Terburuk)",
}

st.title("💳 Prediksi Risiko Gagal Bayar Kredit")
st.write(
    "Masukkan data calon peminjam, lalu model (XGBoost) akan menghitung "
    "**skor risiko gagal bayar**. Aplikasi ini dibuat untuk keperluan pembelajaran "
    "(tugas mata kuliah Pengantar Data Science)."
)

with st.form("form_peminjam"):
    st.subheader("Data peminjam")
    c1, c2 = st.columns(2)
    usia = c1.number_input("Usia (tahun)", min_value=18, max_value=100, value=28)
    pendapatan = c2.number_input("Pendapatan tahunan (dalam US Dollar)", min_value=1000, value=55000, step=1000)
    rumah = c1.selectbox(
        "Status kepemilikan rumah",
        list(PILIHAN_RUMAH.keys()),
        format_func=lambda k: PILIHAN_RUMAH[k],
        help="Status tempat tinggal peminjam saat ini.",
    )
    masa_kerja = c2.number_input("Masa kerja (tahun)", min_value=0.0, max_value=60.0, value=4.0, step=1.0)
    riwayat_default = c1.selectbox("Pernah gagal bayar sebelumnya?", ["Tidak", "Ya"], help="Riwayat gagal bayar pada catatan kredit peminjam.")
    lama_kredit = c2.number_input("Lama riwayat kredit (tahun)", min_value=0, max_value=60, value=4)

    st.subheader("Data pinjaman")
    c3, c4 = st.columns(2)
    tujuan = c3.selectbox(
        "Tujuan pinjaman",
        list(PILIHAN_TUJUAN.keys()),
        format_func=lambda k: PILIHAN_TUJUAN[k],
        help="Keperluan utama pengajuan pinjaman.",
    )
    grade = c4.selectbox(
        "Grade pinjaman",
        list(PILIHAN_GRADE.keys()),
        index=1,
        format_func=lambda k: PILIHAN_GRADE[k],
        help="Peringkat pinjaman dari pemberi pinjaman. A = risiko terendah, G = risiko tertinggi.",
    )
    jumlah = c3.number_input("Jumlah pinjaman", min_value=500, value=8000, step=500)
    bunga = c4.number_input("Suku bunga (%)", min_value=1.0, max_value=40.0, value=11.0, step=0.5)

    st.caption(
        "Nominal uang mengikuti satuan pada dataset (dataset tidak menyebutkan mata uangnya), "
        "jadi isi dengan angka yang sebanding."
    )
    kirim = st.form_submit_button("Hitung risiko")

if kirim:
    # Fitur turunan: porsi pinjaman terhadap pendapatan (sama seperti di dataset)
    persen_pendapatan = jumlah / pendapatan

    # Susun satu baris data persis seperti saat pelatihan (encoding sama)
    baris = {
        "person_age": usia,
        "person_income": pendapatan,
        "person_emp_length": masa_kerja,
        "loan_grade": "ABCDEFG".index(grade) + 1,
        "loan_amnt": jumlah,
        "loan_int_rate": bunga,
        "loan_percent_income": round(persen_pendapatan, 2),
        "cb_person_default_on_file": 1 if riwayat_default == "Ya" else 0,
        "cb_person_cred_hist_length": lama_kredit,
        "person_home_ownership_OTHER": int(rumah == "OTHER"),
        "person_home_ownership_OWN": int(rumah == "OWN"),
        "person_home_ownership_RENT": int(rumah == "RENT"),
        "loan_intent_EDUCATION": int(tujuan == "EDUCATION"),
        "loan_intent_HOMEIMPROVEMENT": int(tujuan == "HOMEIMPROVEMENT"),
        "loan_intent_MEDICAL": int(tujuan == "MEDICAL"),
        "loan_intent_PERSONAL": int(tujuan == "PERSONAL"),
        "loan_intent_VENTURE": int(tujuan == "VENTURE"),
    }
    data = pd.DataFrame([baris]).reindex(columns=kolom_fitur)

    skor = float(model.predict_proba(data)[0, 1])

    st.subheader("Hasil")
    st.metric("Skor risiko gagal bayar", f"{skor:.1%}")
    st.progress(min(max(skor, 0.0), 1.0))

    if skor >= 0.5:
        st.error("Risiko TINGGI. Disarankan ditolak atau ditinjau manual oleh petugas.")
    elif skor >= 0.3:
        st.warning("Risiko SEDANG. Disarankan peninjauan tambahan (misalnya agunan atau verifikasi).")
    else:
        st.success("Risiko RENDAH. Pengajuan dapat dilanjutkan.")

    st.caption(
        f"Porsi pinjaman terhadap pendapatan dihitung otomatis: {persen_pendapatan:.0%}. "
        "Skor ini berasal dari model dengan pembobotan kelas, sehingga merupakan **skor risiko relatif**, "
        "bukan probabilitas gagal bayar yang sebenarnya. Batas keputusan 50% adalah batas klasifikasi model. "
        "Hasil bukan keputusan kredit resmi."
    )

st.divider()
st.caption("Model: XGBoost | Data: Credit Risk Dataset (Kaggle) | Hanya untuk tujuan edukasi.")
