"""
routes.py
=========
File ini berisi seluruh endpoint (routing) aplikasi:

1. GET  /              -> menampilkan halaman utama (frontend)
2. POST /api/predict   -> menerima upload gambar lalu menjalankan pipeline:
                           BLIP captioning -> TF-IDF -> SVM -> rekomendasi metadata
3. GET  /api/health    -> endpoint sederhana untuk mengecek status server & model

Validasi yang diterapkan pada endpoint upload:
- Ekstensi file harus salah satu dari: jpg, jpeg, png
- Content-Type (MIME type) file harus berupa gambar yang valid
- Ukuran file tidak boleh melebihi MAX_FILE_SIZE_MB
- File kosong (0 byte) ditolak

CATATAN PENTING:
Gambar yang diunggah TIDAK ditulis ke disk (folder uploads/), melainkan
diproses langsung dari memori (bytes). Ini untuk menghindari bug di mana
Uvicorn (mode reload=True) mendeteksi file baru di folder project sebagai
"perubahan kode" lalu me-restart server di tengah request, yang membuat
response terputus dan menyebabkan error "JSON.parse: unexpected end of
data" pada frontend. Lihat app/services/vision_service.py untuk detail.
"""

from fastapi import APIRouter, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.core.config import (
    TEMPLATES_DIR,
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
)
from app.services.vision_service import vision_service
from app.services.ml_service import ml_service
from app.services.metadata_service import metadata_service
from app.services.title_service import title_service

router = APIRouter()
templates = Jinja2Templates(directory=TEMPLATES_DIR)


@router.get("/", response_class=HTMLResponse)
async def home_page(request: Request):
    """Menampilkan halaman utama (UI upload gambar & hasil prediksi)."""
    return templates.TemplateResponse("index.html", {"request": request})


@router.get("/api/health")
async def health_check():
    """Endpoint untuk memastikan server, model BLIP, dan model SVM siap dipakai."""
    return {
        "status": "ok",
        "blip_model_loaded": vision_service.model is not None,
        "svm_model_loaded": ml_service.svm_model is not None,
        "tfidf_vectorizer_loaded": ml_service.tfidf_vectorizer is not None,
    }


def _validate_upload_file(file: UploadFile, file_bytes: bytes) -> None:
    """Melakukan validasi terhadap file yang diunggah.

    Validasi mencakup: nama file, ekstensi, content-type, dan ukuran file.
    Jika tidak valid, akan langsung raise HTTPException dengan pesan yang jelas.
    """
    # 1. Pastikan nama file ada
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nama file tidak ditemukan.")

    # 2. Validasi ekstensi file
    file_ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Tipe file '.{file_ext}' tidak didukung. "
                f"Harap unggah gambar dengan format: {', '.join(ALLOWED_EXTENSIONS).upper()}."
            ),
        )

    # 3. Validasi Content-Type (MIME type) dari browser
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Content-Type file tidak valid. Harap unggah file gambar (JPG/PNG) yang asli.",
        )

    # 4. Validasi file tidak kosong
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="File yang diunggah kosong (0 byte).")

    # 5. Validasi ukuran maksimal file
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Ukuran file terlalu besar. Maksimal {MAX_FILE_SIZE_MB} MB.",
        )


@router.post("/api/predict")
async def predict_image(file: UploadFile = File(...)):
    """Endpoint utama: menerima gambar, lalu menjalankan seluruh pipeline.

    Pipeline:
    1. Validasi file upload.
    2. Generate caption menggunakan BLIP.
    3. Generate rekomendasi metadata
    4. Klasifikasi Judul metadata menggunakan SVM + TFIDF.
    5. Hasil akhir rekomendasi metadata (title, keywords)
    """
    # 1. Baca isi file ke memori & validasi
    file_bytes = await file.read()
    _validate_upload_file(file, file_bytes)

    try:
        # 2. Generate caption menggunakan BLIP
        caption = vision_service.generate_caption(file_bytes)

        # 3. Generate rekomendasi metadata
        title = title_service.refine(caption, file_bytes)

        # 4. Klasifikasi Judul metadata menggunakan SVM + TFIDF
        prediction_result = ml_service.predict_potential(title)

        # 5. Hasil akhir rekomendasi metadata (title, keywords)
        metadata_info = metadata_service.generate_recommendation(caption=caption)
        metadata_info["title"] = title

        # 5. Susun response lengkap untuk frontend
        return {
            "status": "success",
            "data": {
                "caption": caption,
                "prediction": prediction_result["prediction"],
                "prediction_class": prediction_result["prediction_class"],
                "probability": prediction_result["probability"],
                "metadata_recommendation": metadata_info,
            },
        }

    except HTTPException:
        # Lempar ulang HTTPException tanpa diubah (sudah punya status code yang sesuai)
        raise
    except Exception as e:
        # Tangkap semua error tak terduga (model gagal load, gambar corrupt, dll)
        raise HTTPException(status_code=500, detail=f"Terjadi kesalahan saat memproses gambar: {str(e)}")
