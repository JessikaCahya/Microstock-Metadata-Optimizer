"""
metadata_service.py
====================
Service ini bertugas membuat REKOMENDASI metadata yang lebih baik
berdasarkan caption hasil BLIP dan hasil klasifikasi SVM, yaitu:
1. Title       -> judul metadata yang rapi (title case)
2. Keywords    -> daftar kata kunci (ditargetkan 40 keyword)

Pendekatan pembuatan keyword:
- Unigram, bigram, dan trigram diambil langsung dari caption (selaras
  dengan pendekatan N-Gram pada penelitian).
- Kata kunci diperluas menggunakan kamus sinonim/istilah terkait yang umum
  dipakai pada platform microstock (Shutterstock, Adobe Stock, Freepik, dll).
- Jika jumlah keyword dari caption masih kurang dari target, ditambahkan
  keyword umum (generic) yang relevan untuk SEO metadata microstock.

Catatan: modul ini adalah modul RULE-BASED (aturan/heuristik) yang berjalan
TERPISAH dari model Machine Learning (TF-IDF + SVM). Modul ini hanya
membantu menyusun rekomendasi metadata, bukan bagian dari proses klasifikasi.
"""

import re
from typing import List

from app.core.config import TARGET_KEYWORD_COUNT


class MetadataService:
    """Service untuk menyusun rekomendasi title dan keywords metadata."""

    # Stopword umum bahasa Inggris yang tidak perlu dijadikan keyword
    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "on", "in", "at", "of",
        "with", "and", "or", "to", "for", "by", "from", "this", "that",
        "these", "those", "it", "its", "as", "be", "been", "being", "has",
        "have", "had", "do", "does", "did", "but", "if", "then", "than",
        "so", "into", "over", "under", "up", "down", "out", "off", "near",
    }

    # Kamus sinonim/istilah terkait sederhana per kata kunci umum yang
    # sering muncul pada caption hasil image captioning. Digunakan untuk
    # memperluas variasi keyword agar lebih kaya dan relevan secara SEO.
    SYNONYM_MAP = {
        "business": ["corporate", "entrepreneur", "startup", "career", "professional"],
        "businesswoman": ["entrepreneur", "executive", "corporate woman", "ceo"],
        "businessman": ["entrepreneur", "executive", "corporate man", "ceo"],
        "office": ["workplace", "workspace", "corporate office", "interior"],
        "laptop": ["computer", "notebook", "device", "technology", "gadget"],
        "computer": ["laptop", "technology", "device", "pc", "digital"],
        "phone": ["smartphone", "mobile", "device", "technology", "gadget"],
        "smartphone": ["mobile phone", "device", "technology", "communication"],
        "woman": ["female", "lady", "girl", "person", "adult"],
        "man": ["male", "guy", "person", "adult", "gentleman"],
        "people": ["person", "human", "group", "community", "crowd"],
        "child": ["kid", "children", "young", "boy", "girl"],
        "family": ["parent", "children", "home", "together", "relationship"],
        "food": ["meal", "cuisine", "delicious", "dish", "culinary"],
        "coffee": ["drink", "beverage", "cafe", "espresso", "morning"],
        "city": ["urban", "cityscape", "downtown", "metropolitan", "skyline"],
        "nature": ["outdoor", "natural", "environment", "landscape", "green"],
        "mountain": ["landscape", "peak", "hiking", "scenery", "outdoor"],
        "beach": ["sea", "ocean", "coast", "summer", "vacation"],
        "travel": ["tourism", "vacation", "trip", "journey", "destination"],
        "animal": ["wildlife", "pet", "creature", "fauna", "nature"],
        "dog": ["pet", "puppy", "animal", "canine", "domestic animal"],
        "cat": ["pet", "kitten", "animal", "feline", "domestic animal"],
        "car": ["vehicle", "automotive", "transportation", "drive", "auto"],
        "house": ["home", "building", "residence", "property", "architecture"],
        "building": ["architecture", "structure", "urban", "construction", "exterior"],
        "school": ["education", "learning", "student", "classroom", "academic"],
        "student": ["education", "learning", "school", "university", "academic"],
        "doctor": ["medical", "healthcare", "hospital", "physician", "health"],
        "hospital": ["medical", "healthcare", "clinic", "doctor", "health"],
        "money": ["finance", "currency", "investment", "economy", "banking"],
        "shopping": ["retail", "store", "purchase", "consumer", "market"],
        "sport": ["fitness", "exercise", "athlete", "activity", "training"],
        "fitness": ["sport", "exercise", "gym", "workout", "health"],
        "wedding": ["marriage", "bride", "groom", "celebration", "couple"],
        "kitchen": ["cooking", "culinary", "home", "interior", "domestic"],
        "garden": ["plant", "nature", "outdoor", "green", "landscaping"],
        "flower": ["floral", "plant", "nature", "blossom", "garden"],
        "meeting": ["discussion", "conference", "teamwork", "collaboration", "corporate"],
        "team": ["teamwork", "collaboration", "group", "colleague", "partnership"],
        "laptop screen": ["display", "monitor", "technology", "digital screen"],
        "background": ["backdrop", "wallpaper", "texture", "template"],
        "smiling": ["happy", "cheerful", "positive", "joyful"],
        "working": ["work", "job", "occupation", "productivity", "professional"],
        "sitting": ["posing", "resting", "seated"],
        "standing": ["posing", "upright"],
        "holding": ["carrying", "grip", "using"],
        "outdoor": ["outside", "nature", "open air", "exterior"],
        "indoor": ["inside", "interior", "room"],
    }

    # Keyword umum yang relevan untuk SEO metadata microstock pada hampir
    # semua jenis foto, digunakan sebagai pelengkap jika keyword dari
    # caption belum mencapai target jumlah (TARGET_KEYWORD_COUNT).
    GENERIC_KEYWORDS = [
        "photography", "high quality", "professional photo", "stock photo",
        "commercial use", "copy space", "concept", "lifestyle", "modern",
        "design", "creative", "studio shot", "close up", "top view",
        "flat lay", "isolated background", "white background", "minimalist",
        "banner", "template", "mockup", "advertising", "marketing material",
        "presentation", "wallpaper", "horizontal image", "vertical image",
        "natural light", "daylight", "high resolution", "digital art",
        "illustration style", "graphic design", "abstract", "texture",
        "pattern", "season", "celebration", "holiday", "editorial use",
        "royalty free",
    ]

    def generate_recommendation(self, caption: str) -> dict:
        """Fungsi utama: menyusun title dan keywords dari caption.

        Args:
            caption: caption hasil BLIP.

        Returns:
            dict berisi title, keywords, dan keywords_count.
        """
        title = self._build_title(caption)
        keywords = self._build_keywords(caption)

        return {
            "title": title,
            "keywords": keywords,
            "keywords_count": len(keywords),
        }

    def _build_title(self, caption: str) -> str:
        """Membersihkan dan mengubah caption menjadi format Title Case."""
        cleaned = re.sub(r"\s+", " ", caption).strip()
        return cleaned.title()

    def _tokenize(self, caption: str) -> List[str]:
        """Memecah caption menjadi token kata, membuang stopword & kata pendek."""
        cleaned = re.sub(r"[^a-zA-Z0-9\s]", "", caption.lower())
        tokens = [
            t for t in cleaned.split()
            if t not in self.STOPWORDS and len(t) > 2
        ]
        return tokens

    def _build_keywords(self, caption: str) -> List[str]:
        """Menyusun daftar keyword dengan target sejumlah TARGET_KEYWORD_COUNT.

        Urutan prioritas pembuatan keyword:
        1. Unigram (kata tunggal) dari caption.
        2. Bigram (frasa 2 kata) dari caption.
        3. Trigram (frasa 3 kata) dari caption.
        4. Sinonim/istilah terkait dari kata kunci utama caption.
        5. Keyword umum (generic) microstock sebagai pelengkap.
        """
        tokens = self._tokenize(caption)
        keywords: List[str] = []
        seen = set()

        def add_keyword(kw: str):
            kw = kw.strip().lower()
            if kw and kw not in seen:
                seen.add(kw)
                keywords.append(kw)

        # 1. Unigram dari caption
        for token in tokens:
            add_keyword(token)

        # 2. Bigram dari caption (selaras dengan pendekatan N-Gram penelitian)
        for i in range(len(tokens) - 1):
            add_keyword(f"{tokens[i]} {tokens[i + 1]}")

        # 3. Trigram dari caption
        for i in range(len(tokens) - 2):
            add_keyword(f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]}")

        # 4. Sinonim/istilah terkait berdasarkan kata kunci utama
        for token in tokens:
            if token in self.SYNONYM_MAP:
                for synonym in self.SYNONYM_MAP[token]:
                    add_keyword(synonym)
                    if len(keywords) >= TARGET_KEYWORD_COUNT:
                        break
            if len(keywords) >= TARGET_KEYWORD_COUNT:
                break

        # 5. Lengkapi dengan keyword umum microstock jika masih kurang
        for generic in self.GENERIC_KEYWORDS:
            if len(keywords) >= TARGET_KEYWORD_COUNT:
                break
            add_keyword(generic)

        # Potong tepat sejumlah target agar jumlah keyword konsisten
        return keywords[:TARGET_KEYWORD_COUNT]


# Instansiasi service secara global agar bisa dipanggil dari modul lain
metadata_service = MetadataService()
