/* ============================================================
   main.js
   Logika interaksi frontend:
   - Preview gambar sebelum diupload
   - Validasi file di sisi client (extension, ukuran)
   - Mengirim gambar ke backend FastAPI menggunakan Fetch API
   - Menampilkan hasil caption, prediksi SVM, dan rekomendasi metadata
   ============================================================ */

document.addEventListener("DOMContentLoaded", function () {

    // ---------------- Ambil semua elemen DOM yang dibutuhkan ----------------
    const imageInput = document.getElementById("imageInput");
    const previewContainer = document.getElementById("previewContainer");
    const imagePreview = document.getElementById("imagePreview");
    const uploadArea = document.getElementById("uploadArea");
    const btnSubmit = document.getElementById("btnSubmit");
    const btnChangeImage = document.getElementById("btnChangeImage");
    const btnCopyKeywords = document.getElementById("btnCopyKeywords");
    const form = document.getElementById("uploadForm");
    const loadingIndicator = document.getElementById("loadingIndicator");
    const errorAlert = document.getElementById("errorAlert");
    const resultContainer = document.getElementById("resultContainer");
    const emptyState = document.getElementById("emptyState");

    // Konfigurasi validasi (harus selaras dengan backend)
    const VALID_TYPES = ["image/jpeg", "image/jpg", "image/png"];
    const MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB

    let lastKeywords = []; // menyimpan keyword terakhir untuk fitur "salin"

    // ============================================================
    // 1. PREVIEW GAMBAR & VALIDASI SEBELUM UPLOAD
    // ============================================================
    imageInput.addEventListener("change", function () {
        const file = this.files[0];
        if (!file) return;

        // Validasi tipe file (extension/MIME)
        if (!VALID_TYPES.includes(file.type)) {
            showError("File tidak valid. Harap unggah gambar dengan format JPG, JPEG, atau PNG.");
            clearSelection();
            return;
        }

        // Validasi ukuran file
        if (file.size > MAX_FILE_SIZE_BYTES) {
            showError("Ukuran file terlalu besar. Maksimal 5 MB.");
            clearSelection();
            return;
        }

        // Tampilkan preview gambar menggunakan FileReader
        const reader = new FileReader();
        reader.onload = function (e) {
            imagePreview.src = e.target.result;
            previewContainer.classList.remove("d-none");
            uploadArea.classList.add("d-none");
            btnSubmit.disabled = false;
            hideError();
        };
        reader.onerror = function () {
            showError("Gagal membaca file gambar. Silakan coba file lain.");
        };
        reader.readAsDataURL(file);
    });

    // Tombol "Ganti Gambar" -> reset input file
    btnChangeImage.addEventListener("click", function () {
        clearSelection();
    });

    // ============================================================
    // 2. SUBMIT FORM -> KIRIM GAMBAR KE BACKEND (AJAX)
    // ============================================================
    form.addEventListener("submit", async function (e) {
        e.preventDefault();
        const file = imageInput.files[0];

        if (!file) {
            showError("Silakan pilih gambar terlebih dahulu.");
            return;
        }

        setLoadingState(true);
        hideError();

        // Siapkan data gambar dalam bentuk FormData (multipart/form-data)
        const formData = new FormData();
        formData.append("file", file);

        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                body: formData,
            });

            const result = await response.json();

            if (!response.ok) {
                // Backend mengirim pesan error pada field "detail"
                throw new Error(result.detail || "Terjadi kesalahan pada server.");
            }

            displayResults(result.data);

        } catch (error) {
            showError(error.message || "Tidak dapat terhubung ke server. Pastikan server FastAPI berjalan.");
            resultContainer.classList.add("d-none");
            emptyState.classList.remove("d-none");
        } finally {
            setLoadingState(false);
        }
    });

    // ============================================================
    // 3. TAMPILKAN HASIL KE UI
    // ============================================================
    function displayResults(data) {
        // --- Caption hasil BLIP ---
        document.getElementById("resCaption").textContent = `"${data.caption}"`;

        // --- Hasil Prediksi SVM ---
        const elPred = document.getElementById("resPrediction");
        elPred.textContent = data.prediction;
        elPred.className = data.prediction_class === 1
            ? "fw-bold mb-2 text-prediction-high"
            : "fw-bold mb-2 text-prediction-low";

        document.getElementById("resProbability").textContent = data.probability;

        // --- Rekomendasi Metadata: Title & Keywords ---
        document.getElementById("resTitle").textContent = data.metadata_recommendation.title;
        document.getElementById("resKeywordCount").textContent = data.metadata_recommendation.keywords_count;

        lastKeywords = data.metadata_recommendation.keywords || [];

        const keywordsContainer = document.getElementById("resKeywords");
        keywordsContainer.innerHTML = "";
        lastKeywords.forEach(function (kw) {
            const span = document.createElement("span");
            span.className = "keyword-badge";
            span.textContent = kw;
            keywordsContainer.appendChild(span);
        });

        // Tampilkan container hasil, sembunyikan empty state
        resultContainer.classList.remove("d-none");
        emptyState.classList.add("d-none");
    }

    // ============================================================
    // 4. TOMBOL SALIN SEMUA KEYWORD
    // ============================================================
    btnCopyKeywords.addEventListener("click", async function () {
        if (lastKeywords.length === 0) return;

        const textToCopy = lastKeywords.join(", ");
        try {
            await navigator.clipboard.writeText(textToCopy);
            const originalText = btnCopyKeywords.innerHTML;
            btnCopyKeywords.innerHTML = '<i class="fa-solid fa-check"></i> Tersalin!';
            setTimeout(function () {
                btnCopyKeywords.innerHTML = originalText;
            }, 1500);
        } catch (err) {
            showError("Gagal menyalin keyword ke clipboard.");
        }
    });

    // ============================================================
    // 5. HELPER FUNCTIONS
    // ============================================================
    function setLoadingState(isLoading) {
        if (isLoading) {
            btnSubmit.classList.add("d-none");
            loadingIndicator.classList.remove("d-none");
        } else {
            btnSubmit.classList.remove("d-none");
            loadingIndicator.classList.add("d-none");
        }
    }

    function showError(message) {
        errorAlert.textContent = message;
        errorAlert.classList.remove("d-none");
    }

    function hideError() {
        errorAlert.classList.add("d-none");
    }

    function clearSelection() {
        imageInput.value = "";
        previewContainer.classList.add("d-none");
        uploadArea.classList.remove("d-none");
        btnSubmit.disabled = true;
    }
});
