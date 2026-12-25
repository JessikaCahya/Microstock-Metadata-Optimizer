"""
schemas.py
==========
File ini berisi definisi struktur data (schema) menggunakan Pydantic.

Pydantic schema digunakan agar:
1. Response API memiliki struktur yang jelas dan konsisten.
2. FastAPI otomatis membuat dokumentasi (Swagger UI di /docs) yang rapi.
3. Data yang dikirim ke frontend sudah tervalidasi tipenya.

Catatan: Folder "models" di sini berbeda dengan folder "saved_models".
- app/models/      -> berisi skema data Python (Pydantic) untuk API.
- saved_models/    -> berisi file model Machine Learning (.pkl).
"""

from typing import List
from pydantic import BaseModel, Field


class MetadataRecommendation(BaseModel):
    """Struktur data untuk hasil rekomendasi metadata (title, keywords)."""

    title: str = Field(..., description="Judul/title metadata yang direkomendasikan")
    keywords: List[str] = Field(..., description="Daftar keyword hasil rekomendasi")
    keywords_count: int = Field(..., description="Jumlah keyword yang dihasilkan")


class PredictionData(BaseModel):
    """Struktur data inti hasil prediksi yang dikembalikan ke frontend."""

    caption: str = Field(..., description="Caption otomatis hasil model BLIP")
    prediction: str = Field(..., description="Label hasil klasifikasi SVM")
    prediction_class: int = Field(..., description="Index kelas (0=Rendah, 1=Tinggi)")
    probability: float = Field(..., description="Tingkat keyakinan model dalam persen (%)")
    metadata_recommendation: MetadataRecommendation


class PredictionResponse(BaseModel):
    """Struktur response lengkap dari endpoint /api/predict."""

    status: str = Field(default="success")
    data: PredictionData


class ErrorResponse(BaseModel):
    """Struktur response standar saat terjadi error."""

    status: str = Field(default="error")
    detail: str
