"""
vision_service.py
==================
Service ini bertugas mengubah gambar menjadi teks deskripsi (caption)
secara otomatis menggunakan model BLIP (Bootstrapping Language-Image
Pretraining) dari Hugging Face: Salesforce/blip-image-captioning-base.

Alur kerja:
1. Gambar dibuka menggunakan PIL (Pillow).
2. Gambar diproses oleh BlipProcessor menjadi tensor input.
3. Model BLIP menghasilkan urutan token (caption) dari gambar tersebut.
4. Token diterjemahkan kembali menjadi kalimat caption berbahasa Inggris.

Caption inilah yang nantinya dianggap sebagai "metadata awal" yang akan
diproses lebih lanjut oleh model TF-IDF + SVM.
"""

import io

import torch
from PIL import Image, UnidentifiedImageError
from transformers import BlipProcessor, BlipForConditionalGeneration

from app.core.config import BLIP_MODEL_NAME, BLIP_MAX_NEW_TOKENS


class VisionService:
    """Service untuk melakukan image captioning menggunakan model BLIP."""

    def __init__(self):
        self.processor = None
        self.model = None
        # Gunakan GPU (cuda) jika tersedia, jika tidak gunakan CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model()

    def _load_model(self):
        """Memuat processor dan model BLIP dari Hugging Face Hub.

        Proses ini hanya dijalankan SATU KALI saat aplikasi pertama kali
        dijalankan (saat module ini di-import), bukan setiap kali ada
        request, supaya performa tetap cepat.

        Catatan: Pada penggunaan pertama kali, library transformers akan
        mengunduh file model BLIP (+- 990 MB) dari Hugging Face Hub dan
        menyimpannya di cache lokal. Pastikan komputer terhubung internet
        saat pertama kali menjalankan aplikasi.
        """
        try:
            print(f"[INFO] Memuat model BLIP ({BLIP_MODEL_NAME}) ke device '{self.device}' ...")
            self.processor = BlipProcessor.from_pretrained(BLIP_MODEL_NAME)
            self.model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_NAME)
            self.model.to(self.device)
            self.model.eval()  # mode evaluasi/inference, bukan training
            print("[INFO] Model BLIP berhasil dimuat.")
        except Exception as e:
            # Jika model gagal dimuat (misal: tidak ada koneksi internet saat
            # pertama kali download), tampilkan pesan error yang jelas.
            print(f"[ERROR] Gagal memuat model BLIP. Detail: {e}")
            self.processor = None
            self.model = None

    def generate_caption(self, image_bytes: bytes) -> str:
        """Menghasilkan caption otomatis dari data gambar (bytes) di memori.

        Gambar SENGAJA diproses langsung dari memori (tidak ditulis ke disk
        terlebih dahulu). Ini penting karena jika file ditulis ke folder
        project (misal folder uploads/) saat server dijalankan dengan mode
        `reload=True`, Uvicorn akan mendeteksi file baru tersebut sebagai
        "perubahan kode" dan me-restart server di tengah request — request
        yang sedang berjalan akan terputus dan menyebabkan error di frontend
        seperti "JSON.parse: unexpected end of data". Memproses gambar
        langsung dari memori menghindari masalah ini sepenuhnya.

        Args:
            image_bytes: isi file gambar dalam bentuk bytes (hasil file.read()).

        Returns:
            String caption hasil prediksi model BLIP, contoh:
            "young asian businesswoman working on laptop in modern office"

        Raises:
            Exception: jika model belum berhasil dimuat atau gambar rusak/
            tidak bisa dibuka.
        """
        if self.model is None or self.processor is None:
            raise Exception(
                "Model BLIP belum berhasil dimuat. Periksa koneksi internet "
                "atau coba restart aplikasi."
            )

        # 1. Buka gambar dari memori menggunakan Pillow, konversi ke RGB agar
        #    konsisten (beberapa gambar PNG memiliki channel alpha/transparansi)
        try:
            raw_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except UnidentifiedImageError:
            raise Exception("File gambar tidak valid atau rusak (corrupt).")
        except Exception as e:
            raise Exception(f"Gagal membuka file gambar: {e}")

        # 2. Preprocessing gambar menjadi tensor sesuai kebutuhan model BLIP
        inputs = self.processor(images=raw_image, return_tensors="pt").to(self.device)

        # 3. Jalankan inference (tanpa menghitung gradient agar lebih cepat & hemat memori)
        try:
            with torch.no_grad():
                output_ids = self.model.generate(
                     **inputs,
                    max_new_tokens=BLIP_MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    num_return_sequences=1,
                )
        except Exception as e:
            raise Exception(f"Gagal melakukan image captioning: {e}")

        # 4. Decode hasil token menjadi teks caption yang mudah dibaca
        caption = self.processor.decode(output_ids[0], skip_special_tokens=True)

        return caption.strip()


# Instansiasi service secara global agar model BLIP hanya dimuat SATU KALI
# saat aplikasi pertama kali start, lalu dipakai berulang kali untuk setiap request.
vision_service = VisionService()
