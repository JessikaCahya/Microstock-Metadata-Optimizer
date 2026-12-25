"""
ml_service.py

Service untuk:
1. Memuat model TF-IDF dan SVM.
2. Mengubah caption menjadi vektor TF-IDF.
3. Melakukan klasifikasi menggunakan LinearSVC.
4. Menghitung confidence berbasis decision_function.
"""

import os
import numpy as np
import joblib

from app.core.config import (
    MODELS_DIR,
    SVM_MODEL_FILENAME,
    TFIDF_VECTORIZER_FILENAME,
    CLASS_LABELS
)


class MLService:

    def __init__(self):
        self.svm_model = None
        self.tfidf_vectorizer = None
        self._load_models()

    def _load_models(self):
        """Memuat model SVM dan TF-IDF."""

        svm_path = os.path.join(
            MODELS_DIR,
            SVM_MODEL_FILENAME
        )

        tfidf_path = os.path.join(
            MODELS_DIR,
            TFIDF_VECTORIZER_FILENAME
        )

        if not os.path.exists(svm_path) or not os.path.exists(tfidf_path):
            print("[ERROR] File model tidak ditemukan.")
            return

        try:
            print("[INFO] Memuat model TF-IDF dan SVM ...")

            self.tfidf_vectorizer = joblib.load(tfidf_path)
            self.svm_model = joblib.load(svm_path)

            print("[INFO] Model berhasil dimuat.")
            print("[INFO] Tipe SVM:", type(self.svm_model).__name__)
            print("[INFO] Kelas SVM:", self.svm_model.classes_)

        except Exception as e:
            print(f"[ERROR] Gagal memuat model: {e}")

    @staticmethod
    def _sigmoid(x):
        """Mengubah margin menjadi nilai skala 0-1."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def predict_potential(self, text: str) -> dict:

        if self.svm_model is None or self.tfidf_vectorizer is None:
            raise Exception("Model Machine Learning belum dimuat.")

        if not text or not text.strip():
            raise Exception("Teks caption kosong.")

        try:
            # 1. Transformasi teks menggunakan TF-IDF
            text_vectorized = self.tfidf_vectorizer.transform([text])

            # 2. Prediksi kelas SVM
            prediction_raw = self.svm_model.predict(text_vectorized)[0]

            # 3. Konversi label teks menjadi indeks kelas
            label_mapping = {
                "Rendah": 0,
                "Tinggi": 1
            }

            if prediction_raw not in label_mapping:
                raise ValueError(
                    f"Label prediksi tidak dikenal: {prediction_raw}"
                )

            prediction_idx = label_mapping[prediction_raw]

            # 4. Menghitung confidence berdasarkan decision function
            decision_score = float(
                self.svm_model.decision_function(text_vectorized)[0]
            )

            confidence = self._sigmoid(decision_score)

            if prediction_idx == 1:
                prob_percent = round(float(confidence * 100), 2)
            else:
                prob_percent = round(float((1 - confidence) * 100), 2)

            # 5. Mengambil label untuk website
            label = CLASS_LABELS.get(
                prediction_idx,
                "Tidak Diketahui"
            )

            return {
                "prediction": label,
                "prediction_class": prediction_idx,
                "probability": prob_percent,
            }

        except Exception as e:
            raise Exception(
                f"Gagal melakukan prediksi Machine Learning: {str(e)}"
            )


# Instansiasi service
ml_service = MLService()