"""
Klasifikasi Tangisan Bayi (Donate-a-Cry) - Streamlit
Model : SVM / Random Forest + fitur MFCC (dilatih di notebook ADS_.ipynb)
Jalankan : streamlit run app.py
Pastikan file `model_tangisan_bayi.joblib` ada di folder yang sama dengan app.py
(file itu dihasilkan oleh sel "PREDIKSI SUARA BARU" di notebook).
"""
import io
import os

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import butter, lfilter, sosfiltfilt

# ----------------------------------------------------------------------------
# Konfigurasi (harus sama dengan notebook)
# ----------------------------------------------------------------------------
MODEL_PATH = "model_tangisan_bayi.joblib"
SR = 8000
N_MFCC, HOP = 13, 256
UKURAN_FRAME, JARAK_FRAME = 512, 256
AMBANG_YAKIN = 0.50

KELAS_ID = {
    "hungry": "Lapar",
    "tired": "Lelah",
    "discomfort": "Tidak nyaman",
    "belly_pain": "Sakit perut",
    "burping": "Perlu sendawa",
}

FILTER_HIGHPASS = butter(4, 150, btype="highpass", fs=SR, output="sos")


# ----------------------------------------------------------------------------
# Preprocessing & ekstraksi fitur (identik dengan notebook)
# ----------------------------------------------------------------------------
def bersihkan_audio(audio):
    audio = sosfiltfilt(FILTER_HIGHPASS, audio)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    audio = lfilter([1, -0.97], [1], audio)
    return audio


def deteksi_audio_aktif(audio, ambang=0.15):
    energi = librosa.feature.rms(
        y=audio, frame_length=UKURAN_FRAME, hop_length=JARAK_FRAME
    )[0]
    aktif = energi > ambang * energi.max()
    if aktif.sum() < 5:
        aktif[:] = True
    return aktif


def ekstrak_fitur(audio_mentah):
    a = bersihkan_audio(audio_mentah)
    aktif = deteksi_audio_aktif(a)
    m = librosa.feature.mfcc(y=a, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP)
    d = librosa.feature.delta(m, width=3 if m.shape[1] < 9 else 9)
    cen = librosa.feature.spectral_centroid(y=a, sr=SR, n_fft=512, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(a, frame_length=512, hop_length=HOP)
    rms = librosa.feature.rms(y=a, frame_length=512, hop_length=HOP)
    k = aktif[: m.shape[1]]
    m, d, cen, zcr, rms = [f[:, k] for f in (m, d, cen, zcr, rms)]
    return np.r_[
        m.mean(axis=1), m.std(axis=1), d.std(axis=1),
        cen.mean(), cen.std(), zcr.mean(), rms.mean(), rms.std(),
    ]


def prediksi_suara(audio, model):
    fitur = ekstrak_fitur(audio).reshape(1, -1)
    if hasattr(model, "predict_proba"):
        pr = model.predict_proba(fitur)[0]
    else:  # SVM tanpa probabilitas -> softmax dari skor keputusan (perkiraan kasar)
        sk = model.decision_function(fitur)[0]
        pr = np.exp(sk - sk.max())
        pr /= pr.sum()
    tabel = pd.Series(
        pr, index=[KELAS_ID.get(c, c) for c in model.classes_]
    ).sort_values(ascending=False)
    label = tabel.index[0] if tabel.iloc[0] >= AMBANG_YAKIN else "Tidak yakin"
    return label, tabel


# ----------------------------------------------------------------------------
# Util
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def muat_model(path):
    bundel = joblib.load(path)
    return bundel["model"]


def baca_audio(data_bytes):
    audio, _ = librosa.load(io.BytesIO(data_bytes), sr=SR)
    return audio


def plot_audio(audio):
    bersih = bersihkan_audio(audio)
    aktif = deteksi_audio_aktif(bersih)
    t = np.arange(len(bersih)) / SR
    t_frame = librosa.frames_to_time(np.arange(len(aktif)), sr=SR, hop_length=JARAK_FRAME)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3))
    ax[0].plot(np.arange(len(audio)) / SR, audio, lw=0.5)
    ax[0].set_title("Audio asli")
    ax[1].plot(t, bersih, lw=0.5)
    ax[1].fill_between(t_frame, -1, 1, where=aktif, color="green", alpha=0.2)
    ax[1].set_title("Setelah preprocessing (hijau = bagian aktif)")
    for a in ax:
        a.set_xlabel("Waktu (detik)")
        a.set_ylabel("Amplitudo")
    plt.tight_layout()
    return fig


def plot_peluang(tabel):
    fig, ax = plt.subplots(figsize=(6, 3))
    warna = ["#2a9d8f"] + ["#adb5bd"] * (len(tabel) - 1)
    ax.barh(tabel.index[::-1], tabel.values[::-1], color=warna[::-1])
    for i, v in enumerate(tabel.values[::-1]):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Peluang")
    plt.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Klasifikasi Tangisan Bayi", page_icon="👶", layout="centered")
st.title("👶 Klasifikasi Tangisan Bayi")
st.caption("Prediksi penyebab tangisan bayi dari rekaman suara (dataset Donate-a-Cry).")

with st.sidebar:
    st.header("Tentang")
    st.write(
        "Aplikasi ini mengubah rekaman tangisan menjadi fitur MFCC, "
        "lalu mengklasifikasikannya ke 5 kelas:"
    )
    for k, v in KELAS_ID.items():
        st.write(f"- **{v}** (`{k}`)")
    st.info(
        "Hasil hanya perkiraan. Data latih kecil dan tidak seimbang, "
        "jadi jangan dipakai sebagai pengganti penilaian orang tua atau tenaga medis."
    )

# --- Muat model ---
if not os.path.exists(MODEL_PATH):
    st.error(
        f"File model `{MODEL_PATH}` tidak ditemukan.\n\n"
        "Jalankan notebook sampai sel *PREDIKSI SUARA BARU* (menghasilkan file tersebut), "
        "lalu letakkan di folder yang sama dengan `app.py`."
    )
    up_model = st.file_uploader("Atau unggah file model (.joblib) di sini", type=["joblib"])
    if up_model is None:
        st.stop()
    with open(MODEL_PATH, "wb") as f:
        f.write(up_model.getbuffer())
    st.rerun()

model = muat_model(MODEL_PATH)

# --- Input audio ---
tab_upload, tab_rekam = st.tabs(["📁 Unggah file", "🎙️ Rekam langsung"])
data_audio = None

with tab_upload:
    berkas = st.file_uploader("Pilih file .wav", type=["wav"])
    if berkas is not None:
        data_audio = berkas.getvalue()

with tab_rekam:
    if hasattr(st, "audio_input"):
        rekaman = st.audio_input("Rekam suara tangisan")
        if rekaman is not None:
            data_audio = rekaman.getvalue()
    else:
        st.info("Fitur rekam butuh Streamlit >= 1.39. Gunakan tab unggah file.")

# --- Prediksi ---
if data_audio is not None:
    st.audio(data_audio)
    try:
        audio = baca_audio(data_audio)
        if len(audio) < SR * 0.5:
            st.warning("Rekaman terlalu pendek (< 0,5 detik). Hasil mungkin tidak akurat.")
        label, tabel = prediksi_suara(audio, model)
    except Exception as e:
        st.error(f"Gagal memproses audio: {e}")
        st.stop()

    st.subheader("Hasil prediksi")
    if label == "Tidak yakin":
        st.warning(
            f"**Tidak yakin** (peluang tertinggi hanya {tabel.iloc[0]:.1%}, "
            f"di bawah ambang {AMBANG_YAKIN:.0%}). Kandidat terkuat: **{tabel.index[0]}**."
        )
    else:
        st.success(f"**{label}** — peluang {tabel.iloc[0]:.1%}")

    st.pyplot(plot_peluang(tabel))
    with st.expander("Lihat bentuk gelombang & preprocessing"):
        st.pyplot(plot_audio(audio))
    with st.expander("Tabel peluang"):
        st.dataframe(tabel.round(3).to_frame("peluang"))
else:
    st.info("Unggah atau rekam suara tangisan untuk memulai.")
