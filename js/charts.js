/**
 * charts.js
 * Konfigurasi data aktual project (dari models/metrics.json & prepare_dataset.py)
 * serta rendering grafik Chart.js & Confusion Matrix Heatmap interaktif.
 */

const REPORT_CONFIG = {
  dataset: {
    totalImages: 184,
    tidyCount: 91,   // kelas "rapi" (49.46%)
    messyCount: 93,  // kelas "berantakan" / Tidak Rapi (50.54%)
    statsRows: [
      ["Sumber Dataset", "Koleksi citra rak sepatu di lingkungan kampus (data/raw/)"],
      ["Berkas Awal vs Duplikat", "388 kandidat awal -> 204 duplikat dihapus via SHA-256"],
      ["Total Citra Unik", "184 citra (91 Rapi [49,46%] + 93 Berantakan [50,54%])"],
      ["Format Berkas", "JPG, JPEG, PNG"],
      ["Resolusi Pra-pemrosesan", "256 × 256 piksel (cv2.INTER_AREA)"],
      ["Jumlah Fitur Ekstraksi", "42 fitur dari 7 kelompok (data/features_model.csv)"],
      ["Skema Evaluasi", "Nested 5-Fold Stratified Cross-Validation"],
    ],
  },

  // Nilai aktual dari models/metrics.json -> aggregate_metrics
  evaluationMetrics: [
    { label: "Accuracy (OOF)", value: "80,43%", raw: 0.8043 },
    { label: "Precision Makro", value: "80,50%", raw: 0.8050 },
    { label: "Recall Makro", value: "80,41%", raw: 0.8041 },
    { label: "F1-Score Makro", value: "80,41%", raw: 0.8041 },
    { label: "ROC-AUC", value: "87,67%", raw: 0.8767 },
  ],

  // Nilai aktual dari models/metrics.json -> confusion_matrix [[77, 16], [20, 71]]
  // Baris = Aktual [Tidak Rapi (berantakan), Rapi], Kolom = Prediksi [Tidak Rapi, Rapi]
  confusionMatrix: {
    labels: ["Tidak Rapi", "Rapi"],
    matrix: [
      [77, 16],
      [20, 71],
    ],
  },

  // Nilai aktual dari models/metrics.json -> fold_metrics
  foldMetrics: [
    { fold: "Fold 1", accuracy: 83.78, f1_macro: 83.68 },
    { fold: "Fold 2", accuracy: 72.97, f1_macro: 72.47 },
    { fold: "Fold 3", accuracy: 78.38, f1_macro: 78.36 },
    { fold: "Fold 4", accuracy: 83.78, f1_macro: 83.77 },
    { fold: "Fold 5", accuracy: 83.33, f1_macro: 83.33 },
  ],

  // Nilai aktual dari models/metrics.json -> top_feature_importance
  featureImportance: [
    { name: "lbp_3 (LBP)", score: 0.0462 },
    { name: "mean_h (HSV)", score: 0.0461 },
    { name: "lbp_7 (LBP)", score: 0.0345 },
    { name: "lbp_1 (LBP)", score: 0.0344 },
    { name: "lbp_9 (LBP)", score: 0.0305 },
    { name: "spatial_band_density_std", score: 0.0300 },
    { name: "spatial_band_mid_density", score: 0.0300 },
    { name: "skew_g (RGB)", score: 0.0291 },
    { name: "lbp_4 (LBP)", score: 0.0285 },
    { name: "lbp_6 (LBP)", score: 0.0281 },
  ],

  // Skor AUC aktual = 0.8767; koordinat titik kurva bersifat ilustratif karena metrics.json hanya menyimpan skalar roc_auc
  rocCurve: {
    aucLabel: "0,8767",
    fpr: [0.0, 0.03, 0.08, 0.14, 0.17, 0.24, 0.35, 0.5, 0.72, 1.0],
    tpr: [0.0, 0.38, 0.58, 0.72, 0.78, 0.85, 0.91, 0.95, 0.98, 1.0],
  },
};

let classDistChart = null;
let foldChart = null;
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
  const heroTotal = document.getElementById("hero-total-data");
  const heroAcc = document.getElementById("hero-accuracy");
  const heroAuc = document.getElementById("hero-roc-auc");
  if (heroTotal) heroTotal.textContent = `${REPORT_CONFIG.dataset.totalImages} Citra`;
  if (heroAcc) heroAcc.textContent = REPORT_CONFIG.evaluationMetrics[0].value;
  if (heroAuc) heroAuc.textContent = REPORT_CONFIG.evaluationMetrics[4].value;

  const dsTbody = document.getElementById("dataset-stats-tbody");
  if (dsTbody) {
    dsTbody.innerHTML = REPORT_CONFIG.dataset.statsRows
      .map(([attr, val]) => `<tr><td><strong>${attr}</strong></td><td>${val}</td></tr>`)
      .join("");
  }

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
}

function renderConfusionMatrix() {
  const container = document.getElementById("confusion-matrix-container");
  const captionEl = document.getElementById("cm-hover-caption");
  if (!container) return;

  const { labels, matrix } = REPORT_CONFIG.confusionMatrix;
  const total = matrix.flat().reduce((acc, v) => acc + v, 0) || 1;

  const cellsMeta = [
    { r: 0, c: 0, desc: "True Negative (TN): 77 citra Berantakan diprediksi benar sebagai Tidak Rapi.", good: true },
    { r: 0, c: 1, desc: "False Positive (FP): 16 citra Berantakan salah diprediksi sebagai Rapi.", good: false },
    { r: 1, c: 0, desc: "False Negative (FN): 20 citra Rapi salah diprediksi sebagai Tidak Rapi.", good: false },
    { r: 1, c: 1, desc: "True Positive (TP): 71 citra Rapi diprediksi benar sebagai Rapi.", good: true },
  ];

  const getCellStyle = (val, good) => {
    const ratio = val / total;
    if (good) {
      const alpha = (0.22 + ratio * 0.7).toFixed(2);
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
          return `<div class="cm-cell" tabindex="0" style="${getCellStyle(val, m.good)}" data-desc="${m.desc} (${pct}% dari total)">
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
          return `<div class="cm-cell" tabindex="0" style="${getCellStyle(val, m.good)}" data-desc="${m.desc} (${pct}% dari total)">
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
      labels: ["Rapi (91)", "Tidak Rapi / Berantakan (93)"],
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

function renderFoldChart() {
  const canvas = document.getElementById("foldChart");
  if (!canvas || typeof Chart === "undefined") return;

  const c = getThemeColors();
  if (foldChart) foldChart.destroy();

  foldChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels: REPORT_CONFIG.foldMetrics.map((f) => f.fold),
      datasets: [
        {
          label: "Accuracy (%)",
          data: REPORT_CONFIG.foldMetrics.map((f) => f.accuracy),
          backgroundColor: c.primary,
          borderRadius: 6,
        },
        {
          label: "F1-Macro (%)",
          data: REPORT_CONFIG.foldMetrics.map((f) => f.f1_macro),
          backgroundColor: c.secondary,
          borderRadius: 6,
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
        x: { ticks: { color: c.text }, grid: { display: false } },
        y: {
          beginAtZero: true,
          max: 100,
          title: { display: true, text: "Skor (%)", color: c.text },
          ticks: { color: c.muted },
          grid: { color: c.border },
        },
      },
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
          label: "Importance",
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
          title: { display: true, text: "Skor Kepentingan", color: c.text },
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
  renderFoldChart();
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
  renderFoldChart();
  renderRocCurveChart();
  renderFeatureImportanceChart();
};

document.addEventListener("DOMContentLoaded", initChartsAndData);
