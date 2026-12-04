/**
 * charts.js
 * Konfigurasi terpusat dan rendering seluruh grafik & tabel evaluasi
 * (Chart.js + Confusion Matrix Heatmap interaktif).
 */

/* ==========================================================================
   KONFIGURASI TERPUSAT — [GANTI DENGAN HASIL ASLI DARI NOTEBOOK ANDA]
   ========================================================================== */
const REPORT_CONFIG = {
  // [GANTI DENGAN HASIL ASLI] Ringkasan & Statistik Dataset
  dataset: {
    totalImages: 200,
    tidyCount: 100,   // Jumlah citra kelas "Rapi"
    messyCount: 100,  // Jumlah citra kelas "Tidak Rapi"
    statsRows: [
      ["Sumber Dataset", "Koleksi Citra Primer / Lingkungan Kampus [GANTI DENGAN HASIL ASLI]"],
      ["Total Citra Unik", "200 citra (100 Rapi, 100 Tidak Rapi) [GANTI DENGAN HASIL ASLI]"],
      ["Jumlah Kelas", "2 kelas (Rapi, Tidak Rapi)"],
      ["Format Berkas", "JPG, JPEG, PNG"],
      ["Resolusi Asli", "Bervariasi (mis. 640×480 s.d. 1920×1080 px) [GANTI DENGAN HASIL ASLI]"],
      ["Resolusi Input Model", "128 × 128 piksel (Resize pra-pemrosesan) [GANTI DENGAN HASIL ASLI]"],
      ["Pembagian Data", "80% Train (160 citra) / 20% Test (40 citra) Stratified [GANTI DENGAN HASIL ASLI]"],
    ],
  },

  // [GANTI DENGAN HASIL ASLI] Metrik Evaluasi Model Extra Trees
  evaluationMetrics: [
    { label: "Accuracy", value: "84,50%", raw: 0.845 },
    { label: "Precision (Macro)", value: "84,80%", raw: 0.848 },
    { label: "Recall (Macro)", value: "84,50%", raw: 0.845 },
    { label: "F1-Score (Macro)", value: "84,46%", raw: 0.8446 },
    { label: "ROC-AUC", value: "0,892", raw: 0.892 },
  ],

  // [GANTI DENGAN HASIL ASLI] Confusion Matrix [[TN, FP], [FN, TP]]
  // Baris = Aktual [Tidak Rapi, Rapi], Kolom = Prediksi [Tidak Rapi, Rapi]
  confusionMatrix: {
    labels: ["Tidak Rapi", "Rapi"],
    matrix: [
      [17, 3], // Aktual Tidak Rapi: 17 benar Tidak Rapi, 3 salah jadi Rapi
      [3, 17], // Aktual Rapi: 3 salah jadi Tidak Rapi, 17 benar Rapi
    ],
  },

  // [GANTI DENGAN HASIL ASLI] Koordinat Kurva ROC
  rocCurve: {
    aucLabel: "0,892",
    fpr: [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 0.85, 1.0],
    tpr: [0.0, 0.45, 0.68, 0.78, 0.85, 0.9, 0.94, 0.97, 0.99, 1.0],
  },

  // [GANTI DENGAN HASIL ASLI] Feature Importance Teratas
  featureImportance: [
    { name: "LBP Uniform Hist #3 (Tekstur)", score: 0.094 },
    { name: "HOG Edge Orientation #12 (Bentuk)", score: 0.082 },
    { name: "HSV Hue Mean (Warna)", score: 0.075 },
    { name: "HOG Edge Orientation #4 (Bentuk)", score: 0.068 },
    { name: "GLCM Contrast (Tekstur)", score: 0.061 },
    { name: "LBP Uniform Hist #7 (Tekstur)", score: 0.054 },
    { name: "HSV Saturation Std (Warna)", score: 0.048 },
    { name: "Spatial Edge Density (Tata Letak)", score: 0.043 },
  ],

  // [GANTI DENGAN HASIL ASLI] Perbandingan Model Baseline
  baselineModels: [
    { name: "Extra Trees Classifier (Utama)", acc: "84,50%", f1: "84,46%", auc: "0,892", highlight: true },
    { name: "Random Forest Classifier", acc: "82,50%", f1: "82,40%", auc: "0,874", highlight: false },
    { name: "Support Vector Machine (RBF)", acc: "77,50%", f1: "77,25%", auc: "0,831", highlight: false },
    { name: "K-Nearest Neighbors (k=5)", acc: "72,50%", f1: "71,90%", auc: "0,780", highlight: false },
  ],
};

/* ==========================================================================
   STATE INSTANCE CHART.JS
   ========================================================================== */
let classDistChart = null;
let rocChart = null;
let fiChart = null;
let currentDistType = "doughnut";

function getThemeColors() {
  const styles = getComputedStyle(document.documentElement);
  return {
    text: styles.getPropertyValue("--text").trim() || "#0f172a",
    muted: styles.getPropertyValue("--text-muted").trim() || "#475569",
    border: styles.getPropertyValue("--border").trim() || "#d9e4ec",
    primary: styles.getPropertyValue("--primary").trim() || "#0d9488",
    secondary: styles.getPropertyValue("--secondary").trim() || "#0284c7",
    success: styles.getPropertyValue("--success").trim() || "#10b981",
    danger: styles.getPropertyValue("--danger").trim() || "#ef4444",
  };
}

function populateStaticTablesAndCards() {
  // Hero summary values
  const heroTotal = document.getElementById("hero-total-data");
  const heroAcc = document.getElementById("hero-accuracy");
  const heroAuc = document.getElementById("hero-roc-auc");
  if (heroTotal) heroTotal.textContent = `${REPORT_CONFIG.dataset.totalImages} Citra`;
  if (heroAcc) heroAcc.textContent = REPORT_CONFIG.evaluationMetrics[0].value;
  if (heroAuc) heroAuc.textContent = REPORT_CONFIG.evaluationMetrics[4].value;

  // Dataset stats table
  const dsTbody = document.getElementById("dataset-stats-tbody");
  if (dsTbody) {
    dsTbody.innerHTML = REPORT_CONFIG.dataset.statsRows
      .map(([attr, val]) => `<tr><td><strong>${attr}</strong></td><td>${val}</td></tr>`)
      .join("");
  }

  // Evaluation metric cards
  const metricsWrap = document.getElementById("eval-metric-cards");
  if (metricsWrap) {
    metricsWrap.innerHTML = REPORT_CONFIG.evaluationMetrics
      .map(
        (m) => `
        <article class="metric-card">
          <span>${m.label}</span>
          <strong>${m.value}</strong>
        </article>`
      )
      .join("");
  }

  // Baseline comparison table
  const baseTbody = document.getElementById("baseline-comparison-tbody");
  if (baseTbody) {
    baseTbody.innerHTML = REPORT_CONFIG.baselineModels
      .map(
        (m) => `
        <tr ${m.highlight ? 'style="background: rgba(13, 148, 136, 0.10); font-weight: 700;"' : ""}>
          <td>${m.name}</td>
          <td>${m.acc}</td>
          <td>${m.f1}</td>
          <td>${m.auc}</td>
        </tr>`
      )
      .join("");
  }
}

function renderConfusionMatrix() {
  const container = document.getElementById("confusion-matrix-container");
  const captionEl = document.getElementById("cm-hover-caption");
  if (!container) return;

  const { labels, matrix } = REPORT_CONFIG.confusionMatrix;
  const total = matrix.flat().reduce((acc, v) => acc + v, 0) || 1;

  const cellsMeta = [
    { r: 0, c: 0, desc: "True Negative (TN): Sepatu Tidak Rapi diprediksi benar sebagai Tidak Rapi.", good: true },
    { r: 0, c: 1, desc: "False Positive (FP): Sepatu Tidak Rapi salah diprediksi sebagai Rapi.", good: false },
    { r: 1, c: 0, desc: "False Negative (FN): Sepatu Rapi salah diprediksi sebagai Tidak Rapi.", good: false },
    { r: 1, c: 1, desc: "True Positive (TP): Sepatu Rapi diprediksi benar sebagai Rapi.", good: true },
  ];

  const getCellStyle = (val, good) => {
    const ratio = val / total;
    if (good) {
      const alpha = (0.2 + ratio * 0.7).toFixed(2);
      return `background: rgba(13, 148, 136, ${alpha});`;
    }
    const alpha = (0.14 + ratio * 0.65).toFixed(2);
    return `background: rgba(239, 68, 68, ${alpha});`;
  };

  container.innerHTML = `
    <div class="cm-grid" role="table" aria-label="Heatmap Confusion Matrix">
      <div></div>
      <div class="cm-axis-head">Prediksi: ${labels[0]}</div>
      <div class="cm-axis-head">Prediksi: ${labels[1]}</div>

      <div class="cm-axis-head">Aktual: ${labels[0]}</div>
      ${cellsMeta
        .slice(0, 2)
        .map((m) => {
          const val = matrix[m.r][m.c];
          const pct = ((val / total) * 100).toFixed(1);
          return `<div class="cm-cell" tabindex="0" style="${getCellStyle(val, m.good)}" data-desc="${m.desc} (${val} citra / ${pct}%)">
            <strong>${val}</strong><span>${pct}%</span>
          </div>`;
        })
        .join("")}

      <div class="cm-axis-head">Aktual: ${labels[1]}</div>
      ${cellsMeta
        .slice(2, 4)
        .map((m) => {
          const val = matrix[m.r][m.c];
          const pct = ((val / total) * 100).toFixed(1);
          return `<div class="cm-cell" tabindex="0" style="${getCellStyle(val, m.good)}" data-desc="${m.desc} (${val} citra / ${pct}%)">
            <strong>${val}</strong><span>${pct}%</span>
          </div>`;
        })
        .join("")}
    </div>
  `;

  container.querySelectorAll(".cm-cell").forEach((cell) => {
    const showDesc = () => {
      if (captionEl) captionEl.textContent = cell.dataset.desc;
    };
    cell.addEventListener("mouseenter", showDesc);
    cell.addEventListener("focus", showDesc);
  });
}

function renderClassDistributionChart(type = "doughnut") {
  const canvas = document.getElementById("classDistributionChart");
  if (!canvas || typeof Chart === "undefined") return;

  currentDistType = type;
  const c = getThemeColors();
  if (classDistChart) classDistChart.destroy();

  const dataValues = [REPORT_CONFIG.dataset.tidyCount, REPORT_CONFIG.dataset.messyCount];

  classDistChart = new Chart(canvas, {
    type,
    data: {
      labels: ["Rapi", "Tidak Rapi"],
      datasets: [
        {
          label: "Jumlah Citra",
          data: dataValues,
          backgroundColor: [c.success, c.danger],
          borderColor: "transparent",
          borderWidth: 2,
          borderRadius: type === "bar" ? 8 : 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          display: type === "doughnut",
          position: "bottom",
          labels: { color: c.text, padding: 16 },
        },
      },
      scales:
        type === "bar"
          ? {
              x: { ticks: { color: c.text }, grid: { display: false } },
              y: {
                beginAtZero: true,
                ticks: { color: c.muted },
                grid: { color: c.border },
              },
            }
          : {},
    },
  });
}

function renderRocCurveChart() {
  const canvas = document.getElementById("rocCurveChart");
  if (!canvas || typeof Chart === "undefined") return;

  const c = getThemeColors();
  if (rocChart) rocChart.destroy();

  const points = REPORT_CONFIG.rocCurve.fpr.map((x, idx) => ({
    x,
    y: REPORT_CONFIG.rocCurve.tpr[idx],
  }));

  rocChart = new Chart(canvas, {
    type: "line",
    data: {
      datasets: [
        {
          label: `Extra Trees (AUC = ${REPORT_CONFIG.rocCurve.aucLabel})`,
          data: points,
          borderColor: c.primary,
          backgroundColor: "rgba(13, 148, 136, 0.16)",
          fill: true,
          tension: 0.3,
          pointRadius: 4,
          pointBackgroundColor: c.secondary,
        },
        {
          label: "Baseline Acak (AUC = 0,50)",
          data: [
            { x: 0, y: 0 },
            { x: 1, y: 1 },
          ],
          borderColor: c.muted,
          borderDash: [6, 6],
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { color: c.text } },
      },
      scales: {
        x: {
          type: "linear",
          min: 0,
          max: 1,
          title: { display: true, text: "False Positive Rate (FPR)", color: c.text },
          ticks: { color: c.muted },
          grid: { color: c.border },
        },
        y: {
          type: "linear",
          min: 0,
          max: 1.02,
          title: { display: true, text: "True Positive Rate (TPR)", color: c.text },
          ticks: { color: c.muted },
          grid: { color: c.border },
        },
      },
    },
  });
}

function renderFeatureImportanceChart() {
  const canvas = document.getElementById("featureImportanceChart");
  if (!canvas || typeof Chart === "undefined") return;

  const c = getThemeColors();
  if (fiChart) fiChart.destroy();

  const sorted = [...REPORT_CONFIG.featureImportance].sort((a, b) => a.score - b.score);

  fiChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels: sorted.map((f) => f.name),
      datasets: [
        {
          label: "Skor Kepentingan",
          data: sorted.map((f) => f.score),
          backgroundColor: sorted.map((_, idx) =>
            idx >= sorted.length - 3 ? c.primary : c.secondary
          ),
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
      },
      scales: {
        x: {
          beginAtZero: true,
          title: { display: true, text: "Importance Score", color: c.text },
          ticks: { color: c.muted },
          grid: { color: c.border },
        },
        y: {
          ticks: { color: c.text, font: { size: 11 } },
          grid: { display: false },
        },
      },
    },
  });
}

function initChartsAndData() {
  populateStaticTablesAndCards();
  renderConfusionMatrix();
  renderClassDistributionChart(currentDistType);
  renderRocCurveChart();
  renderFeatureImportanceChart();

  document.querySelectorAll("[data-dist-chart]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-dist-chart]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderClassDistributionChart(btn.dataset.distChart);
    });
  });
}

window.refreshChartsTheme = function refreshChartsTheme() {
  renderClassDistributionChart(currentDistType);
  renderRocCurveChart();
  renderFeatureImportanceChart();
};

document.addEventListener("DOMContentLoaded", initChartsAndData);
