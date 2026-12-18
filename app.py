import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# 1. Konfigurasi Halaman Web
st.set_page_config(
    page_title="EWS Performa Siswa",
    page_icon="🎓",
    layout="centered"
)

# 2. Judul & Header Aplikasi
st.title("🎓 Early Warning System (EWS) Performa Akademik")
st.markdown("""
Sistem GUI interaktif ini dikembangkan berdasarkan alur metodologi **CRISP-DM** 
untuk mendeteksi dini risiko akademis siswa berdasarkan faktor-faktor pendukungnya.
""")

# 3. Memuat Model Pipeline yang Telah Dilatih
MODEL_PATH = 'student_performance_rf_model.joblib'

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    else:
        return None

model = load_model()

if model is None:
    st.error(f"Berkas model `{MODEL_PATH}` tidak ditemukan! Pastikan Anda telah melatih dan mengekspor model terlebih dahulu di Colab.")
else:
    st.success("✅ Model Machine Learning (Pipeline Random Forest) berhasil dimuat!")

    # 4. Form Input Data Siswa
    st.markdown("### 📝 Masukkan Data Penilaian Siswa")
    with st.form("input_siswa_form"):
        col1, col2 = st.columns(2)

        with col1:
            hours_studied = st.slider("Jam Belajar / Minggu (Hours Studied)", 1, 40, 15)
            attendance = st.slider("Persentase Kehadiran (Attendance %)", 10, 100, 90)
            sleep_hours = st.slider("Jam Tidur Rata-rata / Malam (Sleep Hours)", 3, 12, 7)
            previous_scores = st.slider("Nilai Ujian Sebelumnya (Previous Scores)", 30, 100, 70)
            tutoring_sessions = st.slider("Jumlah Sesi Bimbingan (Tutoring Sessions)", 0, 10, 1)
            physical_activity = st.slider("Jam Aktivitas Fisik / Minggu (Physical Activity)", 0, 8, 3)

        with col2:
            parental_involvement = st.selectbox("Keterlibatan Orang Tua", ["Low", "Medium", "High"], index=1)
            access_to_resources = st.selectbox("Akses Sumber Belajar", ["Low", "Medium", "High"], index=1)
            extracurricular_activities = st.selectbox("Ikut Ekstrakurikuler?", ["No", "Yes"])
            motivation_level = st.selectbox("Tingkat Motivasi", ["Low", "Medium", "High"], index=1)
            internet_access = st.selectbox("Akses Internet di Rumah?", ["No", "Yes"], index=1)
            family_income = st.selectbox("Pendapatan Keluarga", ["Low", "Medium", "High"], index=1)
            teacher_quality = st.selectbox("Kualitas Pengajar", ["Low", "Medium", "High"], index=1)
            school_type = st.selectbox("Tipe Sekolah", ["Public", "Private"])
            peer_influence = st.selectbox("Pengaruh Teman Sebaya", ["Negative", "Neutral", "Positive"], index=1)
            learning_disabilities = st.selectbox("Ada Hambatan Belajar?", ["No", "Yes"])
            parental_education_level = st.selectbox("Pendidikan Terakhir Orang Tua", ["High School", "Associate's Degree", "Bachelor's Degree", "Master's Degree", "Postgraduate"], index=0)
            distance_from_home = st.selectbox("Jarak dari Rumah ke Sekolah", ["Near", "Moderate", "Far"], index=0)
            gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])

        # Tombol submit
        submitted = st.form_submit_button("Analisis & Prediksi")

    if submitted:
        # Menyusun data ke format DataFrame
        input_data = pd.DataFrame({
            'Hours_Studied': [hours_studied],
            'Attendance': [attendance],
            'Parental_Involvement': [parental_involvement],
            'Access_to_Resources': [access_to_resources],
            'Extracurricular_Activities': [extracurricular_activities],
            'Sleep_Hours': [sleep_hours],
            'Previous_Scores': [previous_scores],
            'Motivation_Level': [motivation_level],
            'Internet_Access': [internet_access],
            'Tutoring_Sessions': [tutoring_sessions],
            'Family_Income': [family_income],
            'Teacher_Quality': [teacher_quality],
            'School_Type': [school_type],
            'Peer_Influence': [peer_influence],
            'Physical_Activity': [physical_activity],
            'Learning_Disabilities': [learning_disabilities],
            'Parental_Education_Level': [parental_education_level],
            'Distance_from_Home': [distance_from_home],
            'Gender': [gender]
        })

        # Melakukan prediksi menggunakan model
        pred_score = model.predict(input_data)[0]

        # Klasifikasi Berdasarkan Batasan Kebijakan Akademis
        if pred_score >= 70:
            status = "Aman"
            color = "green"
            rekomendasi = "Pertahankan metode belajar saat ini. Siswa dinilai memiliki kemandirian belajar yang prima."
        elif pred_score >= 55:
            status = "Butuh Perhatian"
            color = "orange"
            rekomendasi = "Siswa disarankan untuk mengikuti sesi kelompok belajar intensif atau bimbingan tambahan (tutoring)."
        else:
            status = "Prioritas Intervensi"
            color = "red"
            rekomendasi = "Saran Tindakan Cepat: Segera lakukan pemanggilan orang tua, agendakan sesi konseling empat mata dengan BK, dan berikan pendampingan akademik khusus."

        # Menampilkan Output Prediksi
        st.markdown("--- ")
        st.markdown("### 📊 Hasil Analisis Akademik")

        # Tampilan metrik
        st.metric(label="Prediksi Nilai Ujian Akhir (Exam Score)", value=f"{pred_score:.2f} Poin")

        # Tampilan badge status
        st.markdown(f"Status Kelayakan Akademik: <span style='color:{color}; font-weight:bold; font-size:18px;'>{status}</span>", unsafe_allow_html=True)

        # Rekomendasi tindakan
        st.info(f"**Rekomendasi Kebijakan:**\n{rekomendasi}")
