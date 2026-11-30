"""
Aplikasi Streamlit: Klasifikasi Tangisan Bayi (Donate-a-Cry Corpus)
===================================================================
Diadaptasi dari notebook ADS (2).ipynb.

Alur yang sama dengan notebook:
    audio -> high-pass 150 Hz -> normalisasi puncak -> pre-emphasis 0,97
          -> deteksi frame aktif (VAD berbasis RMS) -> 44 fitur (MFCC, delta, spektral)
          -> StandardScaler -> (resampling opsional) -> SVM / Random Forest

Menu:
    1. Beranda
    2. Eksplorasi Data
    3. Preprocessing Audio
    4. Evaluasi Model
    5. Deteksi dari Dataset Asli   <- pilih rekaman dari dataset, bandingkan dengan label aslinya
    6. Prediksi Suara Baru         <- input suara MANUAL (rekam lewat mikrofon / unggah file)

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
import os
import random
import tempfile
import zipfile

import joblib
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from scipy.signal import butter, lfilter, sosfiltfilt
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Deteksi Tangisan Bayi", page_icon="👶", layout="wide")

SR = 8000                       # sample rate (sama dengan dataset)
UKURAN_FRAME = 512
JARAK_FRAME = 256
N_MFCC, HOP = 13, 256
FOLDER_DATA = "donateacry_corpus_cleaned_and_updated_data"
PATH_MODEL = "model_tangisan_bayi.joblib"
N_TARGET = 60                   # jumlah maksimum kelas 'hungry' saat undersampling

KELAS_ID = {"hungry": "Lapar", "tired": "Lelah", "discomfort": "Tidak nyaman",
            "belly_pain": "Sakit perut", "burping": "Perlu sendawa"}
GENDER_ID = {"m": "Laki-laki", "f": "Perempuan"}
AGE_MAP = {"04": "0–4 minggu", "48": "4–8 minggu", "26": "2–6 bulan",
           "72": "7–24 bulan", "22": "2–11 tahun"}
URUT_UMUR = list(AGE_MAP.values())

STRATEGI = ["tanpa penanganan", "class_weight", "SMOTE", "undersampling",
            "undersampling + SMOTE"]
MODEL_FITUR = ["SVM linear", "SVM rbf", "SVM poly", "Random Forest"]
MODEL_DEFAULT, STRATEGI_DEFAULT = "SVM linear", "tanpa penanganan"   # pilihan akhir notebook

KANDIDAT_DATASET = ["donateacry-corpus-master.zip",
                    "data/donateacry-corpus-master.zip",
                    "/content/donateacry-corpus-master.zip",
                    "donateacry-corpus-master"]

FILTER_HIGHPASS = butter(4, 150, btype="highpass", fs=SR, output="sos")

MENU = ["🏠 Beranda", "📊 Eksplorasi Data", "🎛️ Preprocessing Audio", "🧪 Evaluasi Model",
        "🔎 Deteksi dari Dataset Asli", "🎤 Prediksi Suara Baru"]


# ---------------------------------------------------------------------------
# PREPROCESSING & EKSTRAKSI FITUR (sama dengan notebook)
# ---------------------------------------------------------------------------
def bersihkan_audio(audio):
    """High-pass 150 Hz -> normalisasi puncak -> pre-emphasis 0,97."""
    audio = sosfiltfilt(FILTER_HIGHPASS, audio)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return lfilter([1, -0.97], [1], audio)


def deteksi_audio_aktif(audio, ambang=0.15):
    """VAD sederhana: frame aktif jika RMS > 15% dari RMS maksimum."""
    energi = librosa.feature.rms(y=audio, frame_length=UKURAN_FRAME,
                                 hop_length=JARAK_FRAME)[0]
    aktif = energi > ambang * energi.max()
    if aktif.sum() < 5:
        aktif[:] = True
    return aktif


def ekstrak_mfcc_cmvn(audio_mentah):
    """MFCC setelah VAD + CMVN (hanya untuk visualisasi)."""
    a = bersihkan_audio(audio_mentah)
    aktif = deteksi_audio_aktif(a)
    m = librosa.feature.mfcc(y=a, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP)
    m = m[:, aktif[:m.shape[1]]]
    return (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-8)


def ekstrak_fitur(audio_mentah):
    """44 fitur per rekaman: mean/std MFCC, std delta-MFCC, centroid, ZCR, RMS."""
    a = bersihkan_audio(audio_mentah)
    aktif = deteksi_audio_aktif(a)
    m = librosa.feature.mfcc(y=a, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP)
    d = librosa.feature.delta(m, width=3 if m.shape[1] < 9 else 9)
    cen = librosa.feature.spectral_centroid(y=a, sr=SR, n_fft=512, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(a, frame_length=512, hop_length=HOP)
    rms = librosa.feature.rms(y=a, frame_length=512, hop_length=HOP)
    k = aktif[:m.shape[1]]
    m, d, cen, zcr, rms = [f[:, k] for f in (m, d, cen, zcr, rms)]
    return np.r_[m.mean(axis=1), m.std(axis=1), d.std(axis=1),
                 cen.mean(), cen.std(), zcr.mean(), rms.mean(), rms.std()]


def muat_audio(data_bytes):
    """Baca bytes audio (wav/mp3/ogg/flac) -> array mono, sample rate 8 kHz."""
    audio, _ = librosa.load(io.BytesIO(data_bytes), sr=SR, mono=True)
    return audio


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
class SumberData:
    """Pembaca file dari ZIP atau folder biasa."""

    def __init__(self, path):
        self.path = path
        self.zf = None

    def __enter__(self):
        if os.path.isfile(self.path):
            self.zf = zipfile.ZipFile(self.path)
        return self

    def __exit__(self, *args):
        if self.zf is not None:
            self.zf.close()

    def read(self, nama):
        if self.zf is not None:
            return self.zf.read(nama)
        with open(nama, "rb") as f:
            return f.read()


def cari_dataset_default():
    for p in KANDIDAT_DATASET:
        if os.path.exists(p):
            return p
    return KANDIDAT_DATASET[0]


def stempel(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


@st.cache_data(show_spinner=False)
def daftar_file(sumber, stamp):
    """Daftar file .wav di folder data bersih (cleaned_and_updated)."""
    names = []
    if os.path.isfile(sumber) and zipfile.is_zipfile(sumber):
        with zipfile.ZipFile(sumber) as zf:
            names = [n for n in zf.namelist()
                     if n.lower().endswith(".wav") and f"/{FOLDER_DATA}/" in "/" + n]
    elif os.path.isdir(sumber):
        for root, _, files in os.walk(sumber):
            for f in files:
                p = os.path.join(root, f).replace("\\", "/")
                if f.lower().endswith(".wav") and f"/{FOLDER_DATA}/" in "/" + p:
                    names.append(p)
    return sorted(names)


def cek_dataset(sumber):
    if not sumber or not os.path.exists(sumber):
        return False, f"Dataset tidak ditemukan di '{sumber}'."
    n = len(daftar_file(sumber, stempel(sumber)))
    if n == 0:
        return False, (f"Tidak ada file .wav di folder '{FOLDER_DATA}' pada '{sumber}'. "
                       "Pastikan ini ZIP/folder donateacry-corpus.")
    return True, f"{n} rekaman ditemukan."


@st.cache_data(show_spinner="Membaca rekaman & mengekstrak fitur (hanya sekali)…",
               persist="disk")
def bangun_dataset(sumber, stamp):
    """Metadata + fitur 44-dim untuk semua rekaman."""
    names = daftar_file(sumber, stamp)
    rows, fitur, gagal = [], [], 0
    with SumberData(sumber) as s:
        for n in names:
            try:
                b = s.read(n)
                info = sf.info(io.BytesIO(b))
                audio = muat_audio(b)
                f = ekstrak_fitur(audio)
                aktif = deteksi_audio_aktif(bersihkan_audio(audio)).mean() * 100
            except Exception:
                gagal += 1
                continue
            parts = os.path.basename(n)[:-4].split("-")
            rows.append(dict(
                path=n,
                label=n.split("/")[-2],
                gender=parts[-3] if len(parts) >= 3 else "?",
                age=AGE_MAP.get(parts[-2], parts[-2]) if len(parts) >= 2 else "?",
                grup="-".join(parts[:5]),
                sr=info.samplerate,
                durasi=info.duration,
                aktif_pct=round(float(aktif), 2),
            ))
            fitur.append(f)
    return pd.DataFrame(rows), np.array(fitur), gagal


@st.cache_data(show_spinner=False)
def siapkan_split(sumber, stamp):
    """Split train/test per perangkat (group) + fold CV, sama dengan notebook."""
    df, X, _ = bangun_dataset(sumber, stamp)
    y = df["label"].values
    pemisah = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    idx_train, idx_test = next(pemisah.split(X, y, groups=df["grup"]))
    cv_dalam = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = [(idx_train[a], idx_train[b]) for a, b in
             cv_dalam.split(X[idx_train], y[idx_train], groups=df["grup"].iloc[idx_train])]
    min_latih = min(pd.Series(y[tr]).value_counts().min() for tr, _ in folds)
    k_smote = max(1, min(3, int(min_latih) - 1))
    kelas_mayoritas = df["label"].value_counts().idxmax()
    n_target = min(N_TARGET, min(int((y[tr] == kelas_mayoritas).sum()) for tr, _ in folds))
    return idx_train, idx_test, folds, k_smote, kelas_mayoritas, n_target


@st.cache_data(show_spinner=False)
def muat_bytes(sumber, nama):
    with SumberData(sumber) as s:
        return s.read(nama)


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------
def model_dasar(nama, pakai_cw):
    cw = "balanced" if pakai_cw else None
    if nama.startswith("SVM"):
        return SVC(kernel=nama.split()[1], class_weight=cw, random_state=42)
    if nama == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample" if pakai_cw else None,
            random_state=42, n_jobs=-1)
    raise ValueError(nama)


def buat_pipeline(nama, strategi, k_smote, kelas_mayoritas, n_target):
    """skala -> resampling -> model. Resampling hanya aktif saat fit (data latih)."""
    langkah = [("skala", StandardScaler())]
    if "undersampling" in strategi:
        langkah.append(("under", RandomUnderSampler(
            sampling_strategy={kelas_mayoritas: n_target}, random_state=42)))
    if "SMOTE" in strategi:
        langkah.append(("smote", SMOTE(sampling_strategy="not majority",
                                       k_neighbors=k_smote, random_state=42)))
    langkah.append(("model", model_dasar(nama, strategi in ("class_weight", "undersampling"))))
    return ImbPipeline(langkah)


def hitung_metrik(y_true, pred):
    return {"Accuracy": accuracy_score(y_true, pred),
            "Balanced accuracy": balanced_accuracy_score(y_true, pred),
            "F1 macro": f1_score(y_true, pred, average="macro")}


@st.cache_resource(show_spinner="Melatih model…")
def latih_model(sumber, stamp, nama, strategi):
    df, X, _ = bangun_dataset(sumber, stamp)
    y = df["label"].values
    idx_train, idx_test, _, k_smote, kelas_mayoritas, n_target = siapkan_split(sumber, stamp)

    model_uji = buat_pipeline(nama, strategi, k_smote, kelas_mayoritas, n_target)
    model_uji.fit(X[idx_train], y[idx_train])            # tidak pernah melihat data uji
    model_final = buat_pipeline(nama, strategi, k_smote, kelas_mayoritas, n_target)
    model_final.fit(X, y)                                # dilatih pada seluruh data

    try:                                                 # simpan agar bisa dipakai tanpa dataset
        joblib.dump({"model": model_final, "classes": list(model_final.classes_),
                     "sr": SR}, PATH_MODEL)
    except Exception:
        pass

    dummy = DummyClassifier(strategy="most_frequent").fit(X[idx_train], y[idx_train])
    return dict(
        model_uji=model_uji, model_final=model_final,
        pred_test=model_uji.predict(X[idx_test]),
        pred_dummy=dummy.predict(X[idx_test]),
    )


@st.cache_resource(show_spinner=False)
def muat_model_tersimpan(path, stamp):
    return joblib.load(path)["model"]


def prediksi_audio(audio, model, ambang):
    """Kembalikan (label, tabel peluang, apakah peluang asli)."""
    fitur = ekstrak_fitur(audio).reshape(1, -1)
    if hasattr(model, "predict_proba"):
        pr, asli = model.predict_proba(fitur)[0], True
    else:   # SVM tanpa probabilitas -> softmax skor keputusan (perkiraan kasar)
        sk = model.decision_function(fitur)[0]
        pr = np.exp(sk - sk.max())
        pr /= pr.sum()
        asli = False
    tabel = pd.Series(pr, index=[KELAS_ID.get(c, c) for c in model.classes_])
    tabel = tabel.sort_values(ascending=False)
    label = tabel.index[0] if tabel.iloc[0] >= ambang else "Tidak yakin"
    return label, tabel, asli


def jalankan_perbandingan(X, y, idx_train, folds, k_smote, kelas_mayoritas, n_target):
    """Perbandingan semua model x strategi dengan CV (seperti notebook)."""
    def cv_pred(est):
        p = np.empty(len(y), dtype=object)
        for tr, te in folds:
            p[te] = est.fit(X[tr], y[tr]).predict(X[te])
        return p[idx_train].astype(str)

    baris, total, n = [], len(MODEL_FITUR) * len(STRATEGI), 0
    bar = st.progress(0.0, text="Memulai…")
    for nama in MODEL_FITUR:
        for strategi in STRATEGI:
            bar.progress(n / total, text=f"{nama} | {strategi}")
            try:
                pred = cv_pred(buat_pipeline(nama, strategi, k_smote, kelas_mayoritas, n_target))
                baris.append({"Model": nama, "Strategi": strategi,
                              **hitung_metrik(y[idx_train], pred)})
            except Exception as e:
                st.warning(f"Gagal: {nama} | {strategi}: {e}")
            n += 1
    bar.empty()
    return pd.DataFrame(baris)


# ---------------------------------------------------------------------------
# PLOT
# ---------------------------------------------------------------------------
def tampil(fig):
    st.pyplot(fig)
    plt.close(fig)


def plot_gelombang_spektrogram(audio):
    fig, ax = plt.subplots(1, 2, figsize=(11, 2.8))
    librosa.display.waveshow(audio, sr=SR, ax=ax[0])
    ax[0].set_title("Gelombang suara")
    ax[0].set_xlabel("Waktu (detik)")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
    im = librosa.display.specshow(S, sr=SR, x_axis="time", y_axis="hz", ax=ax[1])
    ax[1].set_title("Spektrogram")
    fig.colorbar(im, ax=ax[1], format="%+2.0f dB")
    fig.tight_layout()
    return fig


def plot_preprocessing(audio_asli):
    audio_bersih = bersihkan_audio(audio_asli)
    aktif = deteksi_audio_aktif(audio_bersih)
    t_frame = librosa.frames_to_time(np.arange(len(aktif)), sr=SR, hop_length=JARAK_FRAME)
    fig, ax = plt.subplots(1, 2, figsize=(11, 2.8), sharey=False)
    ax[0].plot(np.arange(len(audio_asli)) / SR, audio_asli, lw=0.5)
    ax[0].set_title("Audio asli")
    ax[1].plot(np.arange(len(audio_bersih)) / SR, audio_bersih, lw=0.5)
    ax[1].fill_between(t_frame, -1, 1, where=aktif, color="green", alpha=0.2)
    ax[1].set_title("Setelah preprocessing (hijau = frame aktif)")
    for a in ax:
        a.set_xlabel("Waktu (detik)")
        a.set_ylabel("Amplitudo")
    fig.tight_layout()
    return fig, float(aktif.mean() * 100)


def plot_peluang(tabel):
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    t = tabel.sort_values()
    ax.barh(t.index, t.values, color=["#2a9d8f" if v == t.max() else "#b8c4c2" for v in t.values])
    for i, v in enumerate(t.values):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, min(1.0, t.max() + 0.2))
    ax.set_xlabel("Peluang / skor relatif")
    fig.tight_layout()
    return fig


def plot_confusion(y_true, pred, classes, judul):
    nama_kelas = [KELAS_ID.get(c, c) for c in classes]
    cm = confusion_matrix(y_true, pred, labels=classes)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=nama_kelas,
                yticklabels=nama_kelas, ax=ax)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title(judul)
    fig.tight_layout()
    return fig


def plot_pca(X, y, classes):
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(Xs)
    svm2d = SVC(kernel="rbf", class_weight="balanced", random_state=42).fit(Z, y)
    xx, yy = np.meshgrid(np.linspace(Z[:, 0].min() - 1, Z[:, 0].max() + 1, 250),
                         np.linspace(Z[:, 1].min() - 1, Z[:, 1].max() + 1, 250))
    k2a = {c: i for i, c in enumerate(classes)}
    zz = np.array([k2a[v] for v in svm2d.predict(np.c_[xx.ravel(), yy.ravel()])]).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.contourf(xx, yy, zz, alpha=0.2, cmap="Set2", levels=np.arange(-0.5, len(classes) + 0.5))
    for c in classes:
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=18, label=KELAS_ID.get(c, c),
                   color=plt.cm.Set2(k2a[c] / 7), edgecolor="k", lw=0.3)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Sebaran rekaman & batas keputusan SVM RBF (PCA 2D)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, pca.explained_variance_ratio_


# ---------------------------------------------------------------------------
# HALAMAN
# ---------------------------------------------------------------------------
def peringatan_performa(df, idx_test, hasil):
    y_test = df["label"].values[idx_test]
    m = hitung_metrik(y_test, hasil["pred_test"])
    b = hitung_metrik(y_test, hasil["pred_dummy"])
    st.warning(
        "**Catatan performa model.** Dataset sangat tidak seimbang. Pada data uji, model ini mencapai "
        f"accuracy **{m['Accuracy']:.2f}**, balanced accuracy **{m['Balanced accuracy']:.2f}**, dan "
        f"F1 macro **{m['F1 macro']:.2f}**, sedangkan strategi 'tebak {KELAS_ID[df['label'].value_counts().idxmax()]} terus' "
        f"mendapat accuracy {b['Accuracy']:.2f}, balanced accuracy {b['Balanced accuracy']:.2f}, "
        f"F1 macro {b['F1 macro']:.2f}. Artinya kemampuan model membedakan kelas minoritas "
        "masih sangat terbatas. Hasil prediksi hanya untuk pembelajaran, **bukan alat diagnosis**."
    )


def halaman_beranda(df, sumber, stamp, nama, strategi):
    st.title("👶 Deteksi Tangisan Bayi")
    st.write("Aplikasi ini mengklasifikasikan tangisan bayi ke lima kategori "
             "(lapar, lelah, tidak nyaman, sakit perut, perlu sendawa) memakai fitur audio "
             "dan model machine learning, berdasarkan **Donate-a-Cry Corpus**.")
    c = st.columns(4)
    c[0].metric("Jumlah rekaman", len(df))
    c[1].metric("Jumlah kelas", df["label"].nunique())
    c[2].metric("Jumlah perangkat (grup)", df["grup"].nunique())
    c[3].metric("Baseline 'tebak mayoritas'", f"{df['label'].value_counts().max() / len(df):.1%}")

    idx_train, idx_test, *_ = siapkan_split(sumber, stamp)
    hasil = latih_model(sumber, stamp, nama, strategi)
    peringatan_performa(df, idx_test, hasil)

    st.subheader("Alur pemrosesan")
    st.markdown(
        "1. **Preprocessing**: high-pass filter 150 Hz → normalisasi puncak → pre-emphasis 0,97\n"
        "2. **VAD**: buang frame dengan RMS < 15% dari RMS maksimum\n"
        "3. **Ekstraksi 44 fitur**: mean & std MFCC (13), std delta-MFCC, spectral centroid, ZCR, RMS\n"
        "4. **Model**: StandardScaler → (resampling opsional) → SVM / Random Forest\n"
        "5. **Validasi**: split per *perangkat* (grup) agar tidak ada kebocoran antar rekaman perangkat yang sama"
    )
    st.info("Gunakan menu di sisi kiri. **Deteksi dari Dataset Asli** membandingkan prediksi dengan label "
            "sebenarnya, **Prediksi Suara Baru** menerima suara yang Anda rekam/unggah sendiri.")


def halaman_eksplorasi(df, sumber):
    st.header("📊 Eksplorasi Data")
    counts = df["label"].value_counts()
    c = st.columns(3)
    c[0].metric("Total rekaman", len(df))
    c[1].metric("Sample rate unik", ", ".join(str(s) for s in df["sr"].unique()))
    c[2].metric("Durasi rata-rata", f"{df['durasi'].mean():.2f} dtk")

    st.subheader("Distribusi kelas")
    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.dataframe(pd.DataFrame({"jumlah": counts, "persen": (counts / len(df) * 100).round(1)}))
    with kanan:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        sns.barplot(x=[KELAS_ID.get(i, i) for i in counts.index], y=counts.values,
                    hue=counts.index, palette="Set2", legend=False, ax=ax)
        for i, v in enumerate(counts.values):
            ax.text(i, v + 4, str(v), ha="center")
        ax.set_ylabel("jumlah file")
        ax.set_title("Jumlah rekaman per kelas")
        fig.tight_layout()
        tampil(fig)

    st.subheader("Jenis kelamin & umur bayi")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    gen = df["gender"].map(GENDER_ID)
    urut_gen = [g for g in ["Laki-laki", "Perempuan"] if g in set(gen)]
    sns.countplot(x=gen, order=urut_gen, ax=axes[0])
    axes[0].bar_label(axes[0].containers[0], padding=2)
    axes[0].set_title("Jenis kelamin bayi")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Jumlah rekaman")
    urut_umur = [u for u in URUT_UMUR if u in set(df["age"])]
    sns.countplot(y=df["age"], order=urut_umur, ax=axes[1])
    axes[1].bar_label(axes[1].containers[0], padding=2)
    axes[1].set_title("Umur bayi")
    axes[1].set_xlabel("Jumlah rekaman")
    axes[1].set_ylabel("")
    fig.tight_layout()
    tampil(fig)

    tabel_umur = pd.crosstab(df["label"].map(KELAS_ID), df["age"]).reindex(columns=urut_umur)
    tabel_umur.index.name, tabel_umur.columns.name = "Kelas", "Umur bayi"
    st.dataframe(tabel_umur)

    st.subheader("Durasi audio per kelas (detik)")
    st.dataframe(df.groupby("label")["durasi"].describe().round(2))

    st.subheader("Contoh rekaman")
    kelas = st.selectbox("Pilih kelas", sorted(df["label"].unique()),
                         format_func=lambda c: f"{KELAS_ID.get(c, c)} ({c})", key="eks_kelas")
    sub = df[df["label"] == kelas].reset_index(drop=True)
    n = st.slider("Rekaman ke-", 1, len(sub), 1, key="eks_n") if len(sub) > 1 else 1
    path = sub.loc[n - 1, "path"]
    b = muat_bytes(sumber, path)
    st.caption(os.path.basename(path))
    st.audio(b, format="audio/wav")
    tampil(plot_gelombang_spektrogram(muat_audio(b)))


def halaman_preprocessing(df, sumber):
    st.header("🎛️ Preprocessing Audio")
    st.write("Sekitar separuh durasi rekaman berisi hening/noise. Preprocessing: **high-pass 150 Hz**, "
             "**normalisasi puncak**, **pre-emphasis 0,97**, lalu **deteksi frame aktif** "
             "(RMS ≥ 15% dari RMS maksimum).")
    c1, c2 = st.columns(2)
    kelas = c1.selectbox("Kelas", sorted(df["label"].unique()),
                         format_func=lambda c: KELAS_ID.get(c, c), key="pre_kelas")
    sub = df[df["label"] == kelas].reset_index(drop=True)
    n = c2.number_input("Rekaman ke-", 1, len(sub), 1, key="pre_n")
    path = sub.loc[int(n) - 1, "path"]
    b = muat_bytes(sumber, path)
    audio = muat_audio(b)
    st.caption(os.path.basename(path))
    st.audio(b, format="audio/wav")
    fig, pct = plot_preprocessing(audio)
    tampil(fig)
    st.metric("Proporsi audio aktif (rekaman ini)", f"{pct:.1f}%")

    st.subheader("MFCC")
    mentah = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP)
    cmvn = ekstrak_mfcc_cmvn(audio)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    ax[0].imshow(mentah, aspect="auto", cmap="magma")
    ax[0].set_title("MFCC mentah")
    ax[1].imshow(cmvn, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
    ax[1].set_title("Setelah VAD + CMVN")
    for a in ax:
        a.set_xlabel("Frame")
        a.set_ylabel("Koefisien ke-")
    fig.tight_layout()
    tampil(fig)

    st.subheader("Proporsi audio aktif seluruh dataset")
    st.dataframe(df["aktif_pct"].describe().round(2).to_frame("Audio aktif (%)"))
    rata = df.groupby("label")["aktif_pct"].mean().round(2)
    rata.index = [KELAS_ID.get(i, i) for i in rata.index]
    st.bar_chart(rata)


def halaman_evaluasi(df, X, sumber, stamp, nama, strategi):
    st.header("🧪 Evaluasi Model")
    y = df["label"].values
    classes = sorted(df["label"].unique())
    idx_train, idx_test, folds, k_smote, kelas_mayoritas, n_target = siapkan_split(sumber, stamp)
    hasil = latih_model(sumber, stamp, nama, strategi)

    st.caption(f"Konfigurasi: **{nama} | {strategi}**  •  Train: {len(idx_train)} rekaman  •  "
               f"Test: {len(idx_test)} rekaman (perangkat tidak overlap dengan data latih)")
    m = hitung_metrik(y[idx_test], hasil["pred_test"])
    b = hitung_metrik(y[idx_test], hasil["pred_dummy"])
    c = st.columns(3)
    for col, k in zip(c, m):
        col.metric(k, f"{m[k]:.3f}", f"{m[k] - b[k]:+.3f} vs baseline",
                   delta_color="normal")
    st.caption(f"Baseline = selalu menebak '{KELAS_ID[kelas_mayoritas]}'. "
               "Balanced accuracy & F1 macro lebih adil daripada accuracy untuk data tidak seimbang.")
    peringatan_performa(df, idx_test, hasil)

    kiri, kanan = st.columns([1, 1])
    with kiri:
        tampil(plot_confusion(y[idx_test], hasil["pred_test"], classes,
                              f"Confusion matrix (data uji)\n{nama} | {strategi}"))
    with kanan:
        rep = classification_report(y[idx_test], hasil["pred_test"], labels=classes,
                                    target_names=[KELAS_ID[c] for c in classes],
                                    zero_division=0, output_dict=True)
        st.dataframe(pd.DataFrame(rep).T.round(3))

    if st.checkbox("Tampilkan sebaran PCA 2D + batas keputusan SVM RBF"):
        fig, var = plot_pca(X, y, classes)
        st.caption(f"Variansi yang dijelaskan: PC1 {var[0]:.1%}, PC2 {var[1]:.1%}")
        tampil(fig)

    st.subheader("Perbandingan semua model & strategi (cross-validation)")
    st.write("Mengulang eksperimen di notebook: 4 model × 5 strategi penanganan ketidakseimbangan, "
             "CV 5-fold per perangkat pada data latih. Proses ini bisa memakan waktu beberapa menit.")
    if st.button("▶️ Jalankan perbandingan"):
        st.session_state["hasil_cv"] = jalankan_perbandingan(
            X, y, idx_train, folds, k_smote, kelas_mayoritas, n_target)
    if "hasil_cv" in st.session_state and len(st.session_state["hasil_cv"]):
        hasil_cv = st.session_state["hasil_cv"]
        urut_s = [s for s in STRATEGI if s in set(hasil_cv["Strategi"])]
        urut_m = list(dict.fromkeys(hasil_cv["Model"]))
        fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
        for a, met in zip(ax, ["F1 macro", "Balanced accuracy"]):
            pv = hasil_cv.pivot(index="Model", columns="Strategi", values=met)
            pv = pv.reindex(index=urut_m, columns=urut_s)
            sns.heatmap(pv, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0,
                        vmax=max(0.5, np.nanmax(pv.values)), ax=a)
            a.set_title(f"{met} (CV di data latih)")
            a.set_xlabel("")
            a.set_ylabel("")
            a.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        tampil(fig)
        st.dataframe(hasil_cv.sort_values("F1 macro", ascending=False).round(3).reset_index(drop=True))


def blok_hasil_prediksi(label, tabel, asli, ambang):
    if label == "Tidak yakin":
        st.warning(f"### Tidak yakin\nPeluang tertinggi ({tabel.index[0]}: {tabel.iloc[0]:.2f}) "
                   f"di bawah ambang {ambang:.2f}.")
    else:
        st.success(f"### Prediksi: {label}\nPeluang tertinggi {tabel.iloc[0]:.2f}")
    tampil(plot_peluang(tabel))
    if not asli:
        st.caption("Model SVM di sini tidak menghasilkan probabilitas asli. Angka dihitung dari softmax "
                   "skor keputusan, jadi hanya perkiraan kasar (skor relatif antar kelas).")


def halaman_deteksi_dataset(df, X, sumber, stamp, nama, strategi, ambang):
    st.header("🔎 Deteksi dari Dataset Asli")
    st.write("Pilih sebuah rekaman dari dataset, lalu model akan mendeteksi jenis tangisannya dan "
             "membandingkannya dengan **label asli**. Model yang dipakai dilatih hanya dengan data latih, "
             "jadi rekaman dari *data uji* adalah evaluasi yang jujur.")
    idx_train, idx_test, *_ = siapkan_split(sumber, stamp)
    hasil = latih_model(sumber, stamp, nama, strategi)
    model = hasil["model_uji"]
    set_train = set(int(i) for i in idx_train)

    c1, c2 = st.columns(2)
    mode = c1.radio("Sumber rekaman", ["Data uji (belum pernah dilihat model)",
                                       "Seluruh dataset (termasuk data latih)"], key="dd_mode")
    pilih_kelas = c2.selectbox("Filter kelas asli", ["Semua"] + sorted(df["label"].unique()),
                               format_func=lambda c: c if c == "Semua" else KELAS_ID.get(c, c),
                               key="dd_kelas")
    kandidat = idx_test if mode.startswith("Data uji") else np.arange(len(df))
    kandidat = [int(i) for i in kandidat if pilih_kelas == "Semua" or df["label"].iloc[i] == pilih_kelas]
    if not kandidat:
        st.info("Tidak ada rekaman yang cocok dengan filter.")
        return

    if st.session_state.get("dd_file") not in kandidat:
        st.session_state["dd_file"] = kandidat[0]

    def _acak(opsi):
        st.session_state["dd_file"] = random.choice(opsi)

    col_a, col_b = st.columns([4, 1])
    i = col_a.selectbox(f"Pilih rekaman ({len(kandidat)} tersedia)", kandidat,
                        format_func=lambda k: os.path.basename(df["path"].iloc[k]), key="dd_file")
    col_b.write("")
    col_b.write("")
    col_b.button("🎲 Acak", on_click=_acak, args=(kandidat,))

    path = df["path"].iloc[i]
    b = muat_bytes(sumber, path)
    audio = muat_audio(b)
    label, tabel, asli = prediksi_audio(audio, model, ambang)
    aktual = KELAS_ID.get(df["label"].iloc[i], df["label"].iloc[i])

    kiri, kanan = st.columns([3, 2])
    with kiri:
        st.audio(b, format="audio/wav")
        tampil(plot_gelombang_spektrogram(audio))
        st.caption(f"Bayi: {GENDER_ID.get(df['gender'].iloc[i], '?')}, umur {df['age'].iloc[i]}")
    with kanan:
        st.markdown(f"**Label asli:** {aktual}")
        if label == aktual:
            st.markdown("✅ **Prediksi benar**")
        elif label == "Tidak yakin":
            st.markdown("❔ **Model tidak yakin**")
        else:
            st.markdown("❌ **Prediksi salah**")
        if i in set_train:
            st.info("Rekaman ini termasuk **data latih**, jadi model pernah melihatnya. "
                    "Hasilnya terlalu optimistis.")
        blok_hasil_prediksi(label, tabel, asli, ambang)

    with st.expander("Hasil model pada seluruh data uji"):
        tbl = pd.DataFrame({
            "file": [os.path.basename(df["path"].iloc[k]) for k in idx_test],
            "label asli": [KELAS_ID.get(df["label"].iloc[k], df["label"].iloc[k]) for k in idx_test],
            "prediksi": [KELAS_ID.get(p, p) for p in hasil["pred_test"]],
        })
        tbl["benar"] = tbl["label asli"] == tbl["prediksi"]
        st.write(f"Benar {int(tbl['benar'].sum())} dari {len(tbl)} rekaman "
                 f"({tbl['benar'].mean():.1%}).")
        st.dataframe(tbl)


def halaman_prediksi_baru(model, ambang, sumber_model):
    st.header("🎤 Prediksi Suara Baru")
    st.write("Masukkan suara tangisan bayi **secara manual**: rekam langsung lewat mikrofon atau unggah file audio.")
    st.caption(f"Model yang dipakai: {sumber_model}")
    st.info("Tips: rekam ±5–10 detik di ruangan tenang, mikrofon dekat bayi, tanpa musik/suara lain. "
            "Dataset latih berupa klip ±7 detik dengan sample rate 8 kHz (audio Anda akan "
            "otomatis diubah ke 8 kHz).")

    tab_rekam, tab_unggah = st.tabs(["🎙️ Rekam dari mikrofon", "📁 Unggah file audio"])
    data = None
    with tab_rekam:
        if hasattr(st, "audio_input"):
            rekaman = st.audio_input("Tekan untuk mulai merekam")
            if rekaman is not None:
                data = rekaman.getvalue()
        else:
            st.warning("Versi Streamlit Anda belum mendukung perekaman. Jalankan "
                       "`pip install -U streamlit` atau gunakan tab unggah file.")
    with tab_unggah:
        file = st.file_uploader("Pilih file audio", type=["wav", "mp3", "ogg", "flac"])
        if file is not None:
            data = file.getvalue()

    if data is None:
        st.stop()

    try:
        audio = muat_audio(data)
    except Exception as e:
        st.error(f"Audio tidak dapat dibaca: {e}")
        st.stop()

    durasi = len(audio) / SR
    if durasi < 0.5:
        st.error("Audio terlalu pendek (kurang dari 0,5 detik).")
        st.stop()
    if np.max(np.abs(audio)) < 1e-4:
        st.error("Audio terdeteksi hening. Coba rekam ulang dengan volume lebih jelas.")
        st.stop()
    if durasi > 15:
        st.warning(f"Durasi {durasi:.1f} detik. Model dilatih dengan klip ±7 detik, "
                   "hasil bisa kurang akurat untuk rekaman panjang.")

    st.audio(data)
    label, tabel, asli = prediksi_audio(audio, model, ambang)
    kiri, kanan = st.columns([3, 2])
    with kiri:
        fig, pct = plot_preprocessing(audio)
        tampil(fig)
        st.caption(f"Durasi {durasi:.1f} detik • proporsi audio aktif {pct:.0f}%")
    with kanan:
        blok_hasil_prediksi(label, tabel, asli, ambang)
    st.caption("⚠️ Hasil hanya perkiraan untuk pembelajaran dan bukan diagnosis medis. "
               "Jika bayi tampak tidak sehat, hubungi tenaga kesehatan.")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    with st.sidebar:
        st.title("👶 Tangisan Bayi")
        halaman = st.radio("Menu", MENU, label_visibility="collapsed")
        st.divider()

        ok_default, _ = cek_dataset(cari_dataset_default())
        with st.expander("⚙️ Dataset & model", expanded=not ok_default):
            sumber = st.text_input("Lokasi dataset (ZIP atau folder)", value=cari_dataset_default())
            up = st.file_uploader("…atau unggah ZIP dataset", type=["zip"])
            if up is not None:
                path_up = os.path.join(tempfile.gettempdir(), "donateacry_upload.zip")
                ciri = (up.name, up.size)
                if st.session_state.get("ciri_zip") != ciri or not os.path.exists(path_up):
                    with open(path_up, "wb") as f:
                        f.write(up.getbuffer())
                    st.session_state["ciri_zip"] = ciri
                sumber = path_up
            nama = st.selectbox("Model", MODEL_FITUR, index=MODEL_FITUR.index(MODEL_DEFAULT))
            strategi = st.selectbox("Penanganan ketidakseimbangan", STRATEGI,
                                    index=STRATEGI.index(STRATEGI_DEFAULT))
            st.caption("Default = pilihan akhir di notebook (SVM linear, tanpa penanganan).")
        ambang = st.slider("Ambang keyakinan", 0.2, 0.9, 0.5, 0.05,
                           help="Jika peluang tertinggi di bawah nilai ini, hasil ditampilkan sebagai 'Tidak yakin'.")

    siap, pesan = cek_dataset(sumber)
    stamp = stempel(sumber)

    # Prediksi suara baru: boleh memakai model tersimpan walau dataset tidak ada
    if halaman == MENU[5]:
        if siap:
            model = latih_model(sumber, stamp, nama, strategi)["model_final"]
            halaman_prediksi_baru(model, ambang, f"{nama} | {strategi} (dilatih pada seluruh dataset)")
        elif os.path.exists(PATH_MODEL):
            st.warning(f"{pesan} Memakai model tersimpan `{PATH_MODEL}`.")
            model = muat_model_tersimpan(PATH_MODEL, stempel(PATH_MODEL))
            halaman_prediksi_baru(model, ambang, f"file {PATH_MODEL}")
        else:
            st.error(f"{pesan} Letakkan dataset (donateacry-corpus-master.zip) di folder yang sama "
                     f"dengan app.py, atau isi lokasinya di sidebar, agar model dapat dilatih.")
        return

    if not siap:
        st.title("👶 Deteksi Tangisan Bayi")
        st.error(pesan)
        st.markdown(
            "Letakkan **donateacry-corpus-master.zip** di folder yang sama dengan `app.py`, "
            "atau isi lokasinya / unggah ZIP-nya di sidebar (⚙️ Dataset & model). "
            "Dataset: https://github.com/gveres/donateacry-corpus")
        st.stop()

    df, X, gagal = bangun_dataset(sumber, stamp)
    if gagal:
        st.sidebar.warning(f"{gagal} file gagal dibaca dan dilewati.")

    if halaman == MENU[0]:
        halaman_beranda(df, sumber, stamp, nama, strategi)
    elif halaman == MENU[1]:
        halaman_eksplorasi(df, sumber)
    elif halaman == MENU[2]:
        halaman_preprocessing(df, sumber)
    elif halaman == MENU[3]:
        halaman_evaluasi(df, X, sumber, stamp, nama, strategi)
    elif halaman == MENU[4]:
        halaman_deteksi_dataset(df, X, sumber, stamp, nama, strategi, ambang)


main()
