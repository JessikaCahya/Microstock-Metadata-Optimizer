"""
run.py
======
Script sederhana untuk menjalankan aplikasi dari root folder project.

Cara pakai (pastikan virtual environment sudah aktif & dependencies
sudah terinstall):

    python run.py

Server akan berjalan di: http://127.0.0.1:8000
Dokumentasi API otomatis (Swagger UI): http://127.0.0.1:8000/docs
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,  # auto-reload saat ada perubahan kode (mode development)
        # Dibatasi hanya ke folder source code agar penulisan file di folder
        # lain (mis. uploads/) tidak memicu restart server di tengah request.
        reload_dirs=["app", "templates", "static"],
    )
