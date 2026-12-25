# Sistem Optimasi Metadata Aset Foto Microstock

**Implementasi Website Optimasi Metadata Aset Foto Microstock Menggunakan N-Gram, TF-IDF, dan Support Vector Machine**

Website ini membantu kontributor microstock membuat metadata (title & keywords) untuk
foto yang akan diunggah ke platform microstock (Shutterstock, Adobe Stock, Freepik, dll),
dengan alur sebagai berikut:

1. Pengguna mengunggah gambar.
2. Sistem menghasilkan **caption otomatis** dari gambar menggunakan model **BLIP**
   (`Salesforce/blip-image-captioning-base`, Hugging Face).
3. Caption tersebut dianggap sebagai metadata awal.
4. Metadata awal diproses menggunakan **TF-IDF** (hasil dari preprocessing + N-Gram:
   unigram, bigram, trigram) yang sudah dilatih sebelumnya.
5. Model **Support Vector Machine (SVM)** mengklasifikasikan potensi metadata:
   - `0` = Berpotensi Rendah
   - `1` = Berpotensi Tinggi
6. Sistem menampilkan hasil prediksi beserta tingkat keyakinan (probabilitas).
7. Sistem menyusun **rekomendasi metadata** (title, ±40 keyword).

---

## ✅ Status Model

Model `svm_model.pkl` sudah dilatih dengan konfigurasi yang sesuai judul penelitian:

```python
SVC(kernel="rbf", probability=True)
```

Sehingga `predict_proba()` tersedia secara native dan probabilitas yang
ditampilkan pada website merupakan **probabilitas asli** dari model SVM
(bukan estimasi dari `decision_function`). Kode pada `ml_service.py` tetap
menyediakan mekanisme fallback ke `decision_function()` sebagai jaring
pengaman apabila suatu saat model dilatih ulang tanpa `probability=True`,
namun selama konfigurasi di atas dipertahankan, fallback ini tidak akan pernah dipakai.

---

## 📁 Struktur Project

```
project_microstock/
│
├── app/                          # Seluruh source code backend (Python/FastAPI)
│   ├── main.py                   # Entry point aplikasi FastAPI
│   │
│   ├── core/
│   │   └── config.py             # Konfigurasi global: path folder, konstanta, label kelas
│   │
│   ├── api/
│   │   └── routes.py             # Seluruh endpoint/routing (upload, predict, health check)
│   │
│   ├── models/
│   │   └── schemas.py            # Skema data Pydantic (struktur request/response API)
│   │
│   └── services/                 # Logika bisnis utama (dipisah per tanggung jawab)
│       ├── vision_service.py     # Image captioning menggunakan model BLIP
│       ├── ml_service.py         # Transformasi TF-IDF + klasifikasi SVM
│       └── metadata_service.py   # Penyusun rekomendasi title & keywords
│
├── templates/
│   └── index.html                # Halaman utama (UI Bootstrap 5)
│
├── static/
│   ├── css/style.css             # Styling tambahan
│   └── js/main.js                # Logika interaksi frontend (AJAX, preview gambar)
│
├── uploads/                      # Folder sementara untuk gambar yang diunggah
│                                  # (file otomatis dihapus setelah selesai diproses)
│
├── saved_models/                 # Model Machine Learning hasil training (.pkl)
│   ├── svm_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── run.py                        # Script untuk menjalankan server (python run.py)
├── requirements.txt              # Daftar dependencies Python
├── .gitignore
└── README.md                     # Dokumentasi project (file ini)
```

### Penjelasan Fungsi Setiap Folder

| Folder/File | Fungsi |
|---|---|
| `app/main.py` | Membuat instance FastAPI, mount static folder, daftarkan routing, dan global error handler. |
| `app/core/` | Tempat konfigurasi yang dipakai di banyak file (path folder, konstanta validasi, label kelas). |
| `app/api/` | Tempat seluruh endpoint API didefinisikan (URL, request, response). |
| `app/models/` | Skema/struktur data (Pydantic) untuk request & response API — **berbeda** dengan `saved_models/`. |
| `app/services/` | Logika inti aplikasi: BLIP captioning, prediksi SVM, dan penyusunan rekomendasi metadata. Dipisah dari `routes.py` agar kode lebih rapi dan mudah diuji. |
| `templates/` | File HTML (Jinja2 template) yang ditampilkan ke pengguna. |
| `static/` | File CSS & JavaScript yang dipakai oleh halaman HTML. |
| `uploads/` | Folder penyimpanan sementara gambar yang diunggah pengguna (auto-dibersihkan). |
| `saved_models/` | Berisi file `.pkl` hasil training model TF-IDF & SVM dari Python/Scikit-Learn. |

---

## 🛠️ Teknologi yang Digunakan

**Backend:** Python, FastAPI, Uvicorn, Scikit-Learn, Joblib, Pillow, Transformers, PyTorch
**Frontend:** HTML5, CSS3, Bootstrap 5, JavaScript (Fetch API)
**Model Vision:** `Salesforce/blip-image-captioning-base` (Hugging Face)
**Model NLP:** TF-IDF (N-Gram: unigram, bigram, trigram) + Support Vector Machine

---

## 🚀 Cara Instalasi

### 1. Prasyarat

- **Python 3.10 – 3.13** sudah terinstall ([download di sini](https://www.python.org/downloads/))
- Koneksi internet (untuk mengunduh model BLIP saat pertama kali dijalankan, ±990 MB)
- Minimal RAM 8 GB direkomendasikan (model BLIP + SVM berjalan di CPU)

Cek versi Python yang terinstall:

```bash
python --version
```

### 2. Ekstrak / Clone Project

Pastikan struktur folder project (`project_microstock/`) sudah sesuai seperti pada
bagian **Struktur Project** di atas, lalu buka terminal/command prompt dan arahkan
ke folder tersebut:

```bash
cd project_microstock
```

### 3. Buat Virtual Environment

Sangat disarankan menggunakan virtual environment agar dependencies tidak bentrok
dengan project Python lain di komputer Anda.

```bash
# Membuat virtual environment bernama "venv"
python -m venv venv
```

Aktifkan virtual environment:

```bash
# Windows (Command Prompt)
venv\Scripts\activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate
```

Jika berhasil, akan muncul tulisan `(venv)` di awal baris terminal Anda.

### 4. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Catatan untuk pengguna Windows tanpa GPU NVIDIA:** instalasi `torch` melalui
> `requirements.txt` di atas sudah cukup untuk mode CPU. Jika proses instalasi
> torch terasa lambat/gagal, install secara terpisah menggunakan perintah resmi
> dari PyTorch (CPU only):
>
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```

### 5. Pastikan File Model Sudah Ada

Pastikan dua file berikut sudah berada di folder `saved_models/`:

```
saved_models/svm_model.pkl
saved_models/tfidf_vectorizer.pkl
```

Jika belum ada, salin file hasil training model Anda ke folder tersebut.

---

## ▶️ Cara Menjalankan Project (Localhost)

Pastikan virtual environment sudah aktif (`(venv)` terlihat di terminal), lalu
jalankan salah satu cara berikut:

### Opsi A — Menggunakan `run.py` (paling mudah)

```bash
python run.py
```

### Opsi B — Menggunakan `uvicorn` langsung

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Setelah server berjalan, akan muncul log seperti berikut di terminal:

```
[INFO] Memuat model TF-IDF dan SVM ...
[INFO] Model TF-IDF dan SVM berhasil dimuat.
[INFO] Memuat model BLIP (Salesforce/blip-image-captioning-base) ke device 'cpu' ...
[INFO] Model BLIP berhasil dimuat.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

> Proses memuat model BLIP untuk **pertama kali** membutuhkan waktu beberapa menit
> karena harus mengunduh file model dari Hugging Face Hub. Pada percobaan
> selanjutnya, model sudah tersimpan di cache lokal sehingga proses load lebih cepat.

### Mengakses Website

Buka browser, lalu kunjungi:

```
http://127.0.0.1:8000
```

Dokumentasi API otomatis (Swagger UI) dapat diakses di:

```
http://127.0.0.1:8000/docs
```

Untuk mengecek status model (sudah ter-load atau belum):

```
http://127.0.0.1:8000/api/health
```

### Menghentikan Server

Tekan `CTRL + C` pada terminal tempat server berjalan.

---

## 🧪 Alur Pengujian Cepat

1. Jalankan server (`python run.py`).
2. Buka `http://127.0.0.1:8000` di browser.
3. Klik area upload, pilih gambar (JPG/PNG, maks. 5 MB).
4. Pastikan preview gambar muncul.
5. Klik tombol **Generate Metadata**.
6. Tunggu beberapa saat (proses BLIP + SVM berjalan di server).
7. Hasil yang akan tampil:
   - Caption otomatis dari BLIP
   - Label prediksi (Berpotensi Tinggi/Rendah) beserta probabilitas
   - Title & ±40 keyword rekomendasi

---

## 🩺 Troubleshooting

| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError: No module named 'app'` | Pastikan menjalankan perintah dari folder root project (`project_microstock/`), bukan dari dalam folder `app/`. |
| Model BLIP gagal diunduh / error koneksi | Pastikan komputer terhubung internet. Coba jalankan ulang `python run.py`. |
| `InconsistentVersionWarning` saat load model `.pkl` | Ini hanya **peringatan**, bukan error — terjadi karena versi `scikit-learn` saat training berbeda dengan versi saat ini. Tetap bisa dipakai, namun untuk hasil paling konsisten gunakan versi scikit-learn yang sama persis dengan yang tertulis di `requirements.txt`. |
| Error `predict_proba is not available when probability=False` | Tidak akan terjadi selama `svm_model.pkl` dilatih dengan `probability=True` (lihat bagian **Status Model** di atas). Jika file model diganti dengan versi yang tidak memakai `probability=True`, `ml_service.py` akan otomatis fallback ke `decision_function()` tanpa error. |
| Port 8000 sudah dipakai aplikasi lain | Jalankan dengan port berbeda, contoh: `uvicorn app.main:app --reload --port 8080`. |
| Upload gambar gagal / ditolak | Pastikan format file JPG/JPEG/PNG dan ukuran tidak melebihi 5 MB. |
| Frontend menampilkan error `JSON.parse: unexpected end of data ...` | Sudah diperbaiki pada versi ini. Penyebabnya: gambar yang diunggah sebelumnya ditulis ke folder `uploads/` yang ikut dipantau oleh auto-reload Uvicorn (`reload=True`), sehingga server **me-restart di tengah request** dan koneksi terputus sebelum response selesai dikirim. Perbaikan: gambar sekarang diproses langsung dari memori (`app/services/vision_service.py`) dan `reload_dirs` dibatasi hanya ke folder source code (`run.py` / `app/main.py`). Jika error ini masih muncul, pastikan Anda menjalankan kode versi terbaru dan coba restart server (`CTRL+C` lalu jalankan ulang `python run.py`). |

---

## 📌 Pengembangan Lebih Lanjut (Saran)

- Menambahkan halaman riwayat (history) hasil prediksi menggunakan database
  (misalnya SQLite) jika diperlukan untuk evaluasi lebih lanjut pada skripsi.
- Menambahkan unit test untuk `ml_service.py` dan `metadata_service.py`.
- Menambahkan evaluasi model (confusion matrix, classification report) pada
  bagian lampiran skripsi menggunakan data uji yang sama saat training.

---

## 👤 Catatan

Project ini dibuat sebagai bagian dari penelitian skripsi:

**"Implementasi Website Optimasi Metadata Aset Foto Microstock Menggunakan
N-Gram, TF-IDF, dan Support Vector Machine"**
