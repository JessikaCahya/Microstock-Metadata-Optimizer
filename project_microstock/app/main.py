"""
main.py
=======
File ini adalah TITIK MASUK (entry point) utama aplikasi FastAPI.

Tugas file ini:
1. Membuat instance aplikasi FastAPI.
2. Mendaftarkan (mount) folder static (CSS, JS) agar bisa diakses browser.
3. Mendaftarkan seluruh routing/endpoint dari app/api/routes.py.
4. Menangani error secara global agar pesan error lebih rapi (tidak bocor
   ke pengguna dalam bentuk stack trace mentah).
"""

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from app.api.routes import router
from app.core.config import STATIC_DIR, APP_NAME, APP_DESCRIPTION, APP_VERSION

# ------------------------------------------------------------------
# INISIALISASI APLIKASI FASTAPI
# ------------------------------------------------------------------
app = FastAPI(
    title=APP_NAME,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
)

# ------------------------------------------------------------------
# MOUNTING FOLDER STATIC (CSS, JS, dll)
# ------------------------------------------------------------------
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ------------------------------------------------------------------
# MENDAFTARKAN ROUTER / ENDPOINT
# ------------------------------------------------------------------
app.include_router(router)


# ------------------------------------------------------------------
# GLOBAL EXCEPTION HANDLER
# ------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Menangani error validasi request (misal: field file tidak dikirim)."""
    return JSONResponse(
        status_code=422,
        content={"status": "error", "detail": "Data yang dikirim tidak valid. Pastikan file gambar terlampir."},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Menangkap semua error tak terduga yang tidak tertangani di tempat lain,
    supaya pengguna tidak melihat stack trace mentah dari server."""
    return JSONResponse(
        status_code=500,
        content={"status": "error", "detail": f"Terjadi kesalahan internal pada server: {str(exc)}"},
    )


# ------------------------------------------------------------------
# MENJALANKAN APLIKASI SECARA LANGSUNG (python -m app.main)
# ------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    # reload_dirs dibatasi hanya ke folder source code (app/, templates/, static/)
    # agar perubahan/penulisan file di folder lain (mis. uploads/) tidak memicu
    # auto-reload Uvicorn di tengah request yang sedang berjalan.
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=["app", "templates", "static"],
    )
