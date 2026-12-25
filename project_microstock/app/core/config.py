"""
config.py
==========
File ini berisi seluruh konfigurasi global aplikasi:
- Path folder (uploads, saved_models, static, templates)
- Konstanta validasi file upload
- Konfigurasi model BLIP (image captioning)
- Informasi umum aplikasi

Dengan memusatkan konfigurasi di satu file, kita tidak perlu menulis ulang
path atau konstanta yang sama di banyak file lain (lebih mudah di-maintain).
"""

import os
from pathlib import Path

# ------------------------------------------------------------------
# PATH DASAR PROJECT
# ------------------------------------------------------------------
# ROOT_DIR menunjuk ke folder root project (project_microstock/)
# parent ke-1 = app/core -> app, parent ke-2 = app -> root project
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

# ------------------------------------------------------------------
# PATH FOLDER PENTING
# ------------------------------------------------------------------
# Catatan: UPLOAD_DIR dipertahankan agar struktur folder project tetap
# sesuai (uploads/), namun TIDAK lagi dipakai untuk menulis file gambar
# saat proses prediksi berjalan. Gambar sekarang diproses langsung dari
# memori (lihat app/services/vision_service.py) agar tidak memicu bug
# auto-reload Uvicorn yang memutus koneksi di tengah request.
UPLOAD_DIR = os.path.join(ROOT_DIR, "uploads")          # disediakan untuk kebutuhan lain di masa depan
MODELS_DIR = os.path.join(ROOT_DIR, "saved_models")     # tempat file .pkl
STATIC_DIR = os.path.join(ROOT_DIR, "static")            # file css & js
TEMPLATES_DIR = os.path.join(ROOT_DIR, "templates")      # file html (jinja2)

# Pastikan folder uploads otomatis dibuat jika belum ada
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ------------------------------------------------------------------
# INFORMASI APLIKASI
# ------------------------------------------------------------------
APP_NAME = "Sistem Optimasi Metadata Aset Foto Microstock"
APP_DESCRIPTION = (
    "Website untuk membantu kontributor microstock membuat metadata foto "
    "menggunakan Image Captioning (BLIP) serta klasifikasi potensi metadata "
    "dengan N-Gram, TF-IDF, dan Support Vector Machine (SVM)."
)
APP_VERSION = "1.0.0"

# ------------------------------------------------------------------
# KONFIGURASI VALIDASI FILE UPLOAD
# ------------------------------------------------------------------
# Ekstensi gambar yang diperbolehkan untuk diunggah
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# Content-Type (MIME type) yang diperbolehkan, dicek selain ekstensi file
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png"}

# Maksimal ukuran file upload (dalam MB), bisa disesuaikan kebutuhan
MAX_FILE_SIZE_MB = 5
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# ------------------------------------------------------------------
# KONFIGURASI MODEL VISION (IMAGE CAPTIONING)
# ------------------------------------------------------------------
# Model BLIP dari Hugging Face yang digunakan untuk menghasilkan caption
# otomatis dari gambar yang diunggah pengguna.
BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"

# Maksimal jumlah token yang dihasilkan oleh BLIP saat membuat caption
BLIP_MAX_NEW_TOKENS = 80

# ------------------------------------------------------------------
# KONFIGURASI MODEL MACHINE LEARNING (TF-IDF + SVM)
# ------------------------------------------------------------------
SVM_MODEL_FILENAME = "svm_model.pkl"
TFIDF_VECTORIZER_FILENAME = "tfidf_vectorizer.pkl"

# Label hasil klasifikasi sesuai ketentuan penelitian:
# 0 = Berpotensi Rendah, 1 = Berpotensi Tinggi
CLASS_LABELS = {
    0: "Berpotensi Rendah",
    1: "Berpotensi Tinggi",
}

# ------------------------------------------------------------------
# KONFIGURASI REKOMENDASI METADATA
# ------------------------------------------------------------------
# Jumlah keyword yang ditargetkan untuk dihasilkan pada fitur rekomendasi
TARGET_KEYWORD_COUNT = 40
