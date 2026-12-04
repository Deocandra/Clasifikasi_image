/**
 * predict.js
 * Logika unggah gambar dan prediksi simulasi ("Mode Demo / Simulasi")
 * di browser tanpa backend. Riwayat disimpan di memori JavaScript (bukan localStorage).
 */

(function initDemoPredictor() {
  // Riwayat prediksi hanya di memori sesi halaman (bukan localStorage)
  const predictionHistory = [];
  let selectedFile = null;
  let loadedImageElement = null;

  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const previewWrapper = document.getElementById("preview-wrapper");
  const previewImage = document.getElementById("preview-image");
  const previewFilename = document.getElementById("preview-filename");
  const btnResetUpload = document.getElementById("btn-reset-upload");
  const uploadError = document.getElementById("upload-error");
  const btnPredict = document.getElementById("btn-predict");

  const resultEmpty = document.getElementById("result-empty");
  const resultLoading = document.getElementById("result-loading");
  const resultContent = document.getElementById("result-content");
  const resultBox = document.getElementById("result-box");
  const resultIcon = document.getElementById("result-icon");
  const resultLabel = document.getElementById("result-label");
  const resultExplanation = document.getElementById("result-explanation");
  const confidenceValue = document.getElementById("confidence-value");
  const confidenceBar = document.getElementById("confidence-bar");
  const probTidy = document.getElementById("prob-tidy");
  const probMessy = document.getElementById("prob-messy");

  const statTotal = document.getElementById("stat-total");
  const statTidy = document.getElementById("stat-tidy");
  const statMessy = document.getElementById("stat-messy");
  const statAvgConf = document.getElementById("stat-avg-conf");
  const historyTbody = document.getElementById("history-tbody");
  const btnClearHistory = document.getElementById("btn-clear-history");

  if (!dropZone || !fileInput) return;

  function showError(msg) {
    uploadError.textContent = msg;
    uploadError.classList.remove("hidden");
  }

  function clearError() {
    uploadError.textContent = "";
    uploadError.classList.add("hidden");
  }

  function resetUploadState() {
    selectedFile = null;
    loadedImageElement = null;
    fileInput.value = "";
    previewWrapper.classList.add("hidden");
    dropZone.classList.remove("hidden");
    btnPredict.disabled = true;
    clearError();
  }

  function handleSelectedFile(file) {
    clearError();
    if (!file) return;

    const validTypes = ["image/jpeg", "image/png", "image/webp"];
    if (!validTypes.includes(file.type)) {
      showError("Format file tidak didukung. Harap unggah gambar JPG, PNG, atau WEBP.");
      return;
    }

    const maxBytes = 10 * 1024 * 1024;
    if (file.size > maxBytes) {
      showError("Ukuran gambar terlalu besar (maksimum 10 MB).");
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.onload = () => {
        selectedFile = file;
        loadedImageElement = img;
        previewImage.src = e.target.result;
        previewFilename.textContent = `${file.name} (${img.width}×${img.height} px)`;
        dropZone.classList.add("hidden");
        previewWrapper.classList.remove("hidden");
        btnPredict.disabled = false;
      };
      img.onerror = () => {
        showError("File tidak dapat dibaca sebagai gambar yang valid.");
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  }

  /**
   * =========================================================================
   * FUNGSI PREDIKSI SIMULASI (MOCK) — TEMPAT MENGGANTI KE MODEL ASLI
   * =========================================================================
   * Cara mengganti ke model Extra Trees asli:
   * 1. Jika memakai backend REST API (Flask / FastAPI):
   *      const formData = new FormData();
   *      formData.append("file", selectedFile);
   *      const res = await fetch("http://localhost:8000/predict", { method: "POST", body: formData });
   *      const data = await res.json(); // { label: "Rapi", prob_rapi: 0.87, prob_tidak_rapi: 0.13 }
   * 2. Jika memakai model di browser (ONNX Runtime Web / TensorFlow.js):
   *      Ekstrak fitur citra dari canvas 128x128 lalu jalankan session.run(...)
   * =========================================================================
   */
  async function simulateExtraTreesPrediction(imgEl, fileName) {
    // Analisis sederhana pada canvas 64x64 agar hasil simulasi responsif terhadap isi gambar
    const size = 64;
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(imgEl, 0, 0, size, size);

    const { data } = ctx.getImageData(0, 0, size, size);
    let edgeAccum = 0;
    let brightnessAccum = 0;

    for (let y = 0; y < size - 1; y++) {
      for (let x = 0; x < size - 1; x++) {
        const idx = (y * size + x) * 4;
        const rightIdx = (y * size + (x + 1)) * 4;
        const downIdx = ((y + 1) * size + x) * 4;

        const lum = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
        const lumR = 0.299 * data[rightIdx] + 0.587 * data[rightIdx + 1] + 0.114 * data[rightIdx + 2];
        const lumD = 0.299 * data[downIdx] + 0.587 * data[downIdx + 1] + 0.114 * data[downIdx + 2];

        brightnessAccum += lum;
        edgeAccum += Math.abs(lum - lumR) + Math.abs(lum - lumD);
      }
    }

    const pixels = (size - 1) * (size - 1);
    const meanEdge = edgeAccum / pixels;
    const meanBrightness = brightnessAccum / pixels;

    // Heuristik simulasi: tepi terlalu kacau/acak condong ke "Tidak Rapi"
    const normalizedDisorder = Math.min(Math.max((meanEdge - 14) / 38, 0), 1);
    const lightingBonus = meanBrightness > 95 ? 0.06 : -0.04;
    const rawTidyScore = Math.min(Math.max(1 - normalizedDisorder + lightingBonus, 0.18), 0.94);

    // Jika nama file secara eksplisit mengandung kata kunci untuk demo uji cepat
    const lowerName = (fileName || "").toLowerCase();
    let probRapi = rawTidyScore;
    if (lowerName.includes("tidak") || lowerName.includes("berantakan") || lowerName.includes("messy")) {
      probRapi = Math.min(probRapi, 0.28);
    } else if (lowerName.includes("rapi") || lowerName.includes("tidy")) {
      probRapi = Math.max(probRapi, 0.84);
    }

    const probTidakRapi = 1 - probRapi;
    const isTidy = probRapi >= 0.5;
    const confidence = (isTidy ? probRapi : probTidakRapi) * 100;

    return {
      label: isTidy ? "Rapi" : "Tidak Rapi",
      isTidy,
      confidence,
      probRapi: probRapi * 100,
      probTidakRapi: probTidakRapi * 100,
      explanation: isTidy
        ? "Simulasi fitur menunjukkan pola tepi terstruktur dan pencahayaan seimbang sehingga diklasifikasikan sebagai Rapi."
        : "Simulasi fitur mendeteksi keragaman tepi tinggi atau sebaran visual tidak merata sehingga diklasifikasikan sebagai Tidak Rapi.",
    };
  }

  function updateHistoryUI() {
    const total = predictionHistory.length;
    const tidyTotal = predictionHistory.filter((item) => item.isTidy).length;
    const messyTotal = total - tidyTotal;
    const avgConf =
      total > 0
        ? predictionHistory.reduce((acc, item) => acc + item.confidence, 0) / total
        : 0;

    statTotal.textContent = String(total);
    statTidy.textContent = String(tidyTotal);
    statMessy.textContent = String(messyTotal);
    statAvgConf.textContent = `${avgConf.toFixed(1)}%`;

    if (total === 0) {
      historyTbody.innerHTML =
        '<tr><td colspan="5" class="table-empty">Belum ada riwayat prediksi pada sesi ini.</td></tr>';
      return;
    }

    historyTbody.innerHTML = predictionHistory
      .map(
        (item, idx) => `
        <tr>
          <td>${idx + 1}</td>
          <td>${item.fileName}</td>
          <td>
            <span class="placeholder-badge" style="position:static;background:${
              item.isTidy ? "var(--success)" : "var(--danger)"
            };">${item.label}</span>
          </td>
          <td><strong>${item.confidence.toFixed(1)}%</strong></td>
          <td>${item.time}</td>
        </tr>`
      )
      .join("");
  }

  // Event Listeners Upload & Drag-Drop
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleSelectedFile(e.target.files[0]);
    }
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  btnResetUpload.addEventListener("click", resetUploadState);

  // Tombol Prediksi
  btnPredict.addEventListener("click", async () => {
    if (!loadedImageElement || !selectedFile) return;

    resultEmpty.classList.add("hidden");
    resultContent.classList.add("hidden");
    resultLoading.classList.remove("hidden");
    btnPredict.disabled = true;

    // Jeda singkat agar efek loading terasa natural
    await new Promise((resolve) => setTimeout(resolve, 450));

    const res = await simulateExtraTreesPrediction(loadedImageElement, selectedFile.name);

    resultLoading.classList.add("hidden");
    resultContent.classList.remove("hidden");
    btnPredict.disabled = false;

    resultBox.classList.remove("is-tidy", "is-messy");
    resultBox.classList.add(res.isTidy ? "is-tidy" : "is-messy");
    resultIcon.textContent = res.isTidy ? "✅" : "⚠️";
    resultLabel.textContent = res.label;
    resultExplanation.textContent = res.explanation;

    confidenceValue.textContent = `${res.confidence.toFixed(1)}%`;
    confidenceBar.style.width = `${res.confidence.toFixed(1)}%`;
    probTidy.textContent = `${res.probRapi.toFixed(1)}%`;
    probMessy.textContent = `${res.probTidakRapi.toFixed(1)}%`;

    predictionHistory.unshift({
      fileName: selectedFile.name,
      label: res.label,
      isTidy: res.isTidy,
      confidence: res.confidence,
      time: new Date().toLocaleTimeString("id-ID"),
    });
    updateHistoryUI();
  });

  btnClearHistory.addEventListener("click", () => {
    predictionHistory.length = 0;
    updateHistoryUI();
  });
})();
