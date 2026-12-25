"""
title_service.py
================
Merapikan caption BLIP menjadi title bergaya Adobe Stock (offline, berbasis
aturan): caption dirapikan lalu diperkaya dengan tambahan yang bervariasi,
maksimal 70 karakter. Tambahan dipilih dari kondisi gambar (latar, ruang
kosong), tema caption, atau frasa kegunaan. Sebagian title tidak ditambahi.
"""

import io
import random
import re

from PIL import Image, ImageStat

MAX_TITLE_LENGTH = 80

# Pembuka caption yang tidak memberi informasi
OPENINGS = re.compile(
    r"^(there (is|are)|this is|it is|"
    r"(a |an )?(close[- ]?up )?(stock )?(photo|photograph|picture|image)( of)?)\s+"
)

# Kata "sampah" yang kadang muncul dari BLIP
NOISE = re.compile(r"\b(arafed|araffe|arafly)\b")

ARTICLES = {"a", "an", "the"}

# Kata yang tidak boleh berada di ujung title setelah dipotong
DANGLING = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "with", "to",
    "for", "by", "from", "near", "while", "is", "are", "his", "her", "their",
}

# Tambahan sesuai tema: (kata pemicu di caption, pilihan tambahan)
THEMES = [
    ({"santa", "christmas"}, ["for christmas holiday", "christmas season concept"]),
    ({"office", "business", "laptop", "meeting"}, ["business concept", "work lifestyle concept"]),
    ({"food", "plate", "coffee", "fruit"}, ["food and drink concept"]),
    ({"mountain", "beach", "lake", "forest"}, ["travel and nature concept"]),
    ({"thumbs"}, ["approval gesture", "positive feedback concept"]),
]

# Frasa kegunaan umum. Silakan tambah atau hapus sesuai selera.
USAGES = ["suitable for ads", "for marketing design", "for advertising banner"]

CHANCE_NO_ADDITION = 0.2  # 20% title dibiarkan tanpa tambahan


class TitleService:
    def refine(self, caption: str, image_bytes: bytes) -> str:
        title = self._clean(caption)

        if random.random() < CHANCE_NO_ADDITION:
            return title

        words = set(re.findall(r"[a-z]+", title.lower()))
        choices = []

        # 1. Berdasarkan isi gambar
        if "background" not in words:
            choices += self._look(image_bytes)
        # 2. Berdasarkan tema caption
        for triggers, additions in THEMES:
            if words & triggers:
                choices += additions

        # 3. Frasa kegunaan: sesekali, atau kalau tidak ada pilihan lain
        if not choices or random.random() < 0.25:
            choices = USAGES

        fitting = [c for c in choices if len(title) + len(c) + 1 <= MAX_TITLE_LENGTH]
        return f"{title} {random.choice(fitting)}" if fitting else title

    def _look(self, image_bytes: bytes) -> list:
        """Cek latar polos/putih dan ruang kosong di sisi kiri atau kanan."""
        img = Image.open(io.BytesIO(image_bytes)).convert("L").resize((120, 120))
        boxes = [(0, 0, 120, 12), (0, 0, 12, 120), (108, 0, 120, 120)]
        edges = [ImageStat.Stat(img.crop(b)) for b in boxes]
        plain = [e for e in edges if e.stddev[0] < 12]
        found = []
        if len(plain) >= 2:
            white = all(e.mean[0] > 225 for e in plain)
            found.append("on white background" if white else "on plain background")

        left = ImageStat.Stat(img.crop((0, 0, 36, 120))).stddev[0]
        right = ImageStat.Stat(img.crop((84, 0, 120, 120))).stddev[0]
        if min(left, right) < 10 and max(left, right) > 25:
            found.append("with copy space")
        return found

    def _clean(self, caption: str) -> str:
        text = NOISE.sub(" ", caption.lower())
        text = re.sub(r"\s+'\s*s\b", "'s", text)  # "person ' s" -> "person's"
        text = re.sub(r"[^a-z0-9\s'-]", " ", text)
        text = " ".join(text.split())

        # Buang pembuka (diulang, mis. "there is a photo of ...")
        previous = None
        while text != previous:
            previous = text
            text = OPENINGS.sub("", text)

        # "man that is holding" -> "man holding"
        text = re.sub(r"\b(that|who|which) (is|are) ", "", text)
        # "woman is sitting" -> "woman sitting"
        text = re.sub(r"\b(is|are) (?=\w+ing\b)", "", text)

        words = []
        for word in text.split():
            if not words or word != words[-1]:  # buang kata berulang
                words.append(word)

        while words and words[0] in ARTICLES:
            words.pop(0)

        # Potong per kata sampai maksimal 70 karakter
        while words and len(" ".join(words)) > MAX_TITLE_LENGTH:
            words.pop()
        while words and words[-1] in DANGLING:
            words.pop()

        title = " ".join(words) or caption.strip()
        return title[:1].upper() + title[1:]


title_service = TitleService()
