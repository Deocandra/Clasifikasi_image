/**
 * main.js
 * Mengatur navigasi sticky, scroll spy, dark/light mode toggle, reading progress,
 * stepper pipeline Data Preparation, copy code, dan ilustrasi before/after slider.
 */

/* ==========================================================================
   DATA STEPPER PIPELINE (BAGIAN 03) — MUDAH DISESUAIKAN
   ========================================================================== */
const PIPELINE_STEPS = [
  {
    title: "1. Load Gambar & Konversi Ruang Warna",
    desc: "Membaca file citra dari direktori kelas (Rapi / Tidak Rapi) dan mengonversinya dari BGR ke RGB.",
    code: `import cv2\n\nimg_bgr = cv2.imread("assets/images/rapi-1.jpg")\nimg_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)\nprint("Ukuran asli:", img_rgb.shape)`,
  },
  {
    title: "2. Resize Citra ke Ukuran Seragam (128×128)",
    desc: "Menyeragamkan resolusi seluruh citra sepatu agar dimensi vektor fitur yang dihasilkan selalu identik.",
    code: `TARGET_SIZE = (128, 128)\nimg_resized = cv2.resize(img_rgb, TARGET_SIZE, interpolation=cv2.INTER_AREA)`,
  },
  {
    title: "3. Normalisasi Intensitas Piksel",
    desc: "Menskalakan nilai piksel dari rentang [0, 255] menjadi [0.0, 1.0] untuk stabilitas perhitungan numerik.",
    code: `import numpy as np\n\nimg_norm = img_resized.astype(np.float32) / 255.0`,
  },
  {
    title: "4. Augmentasi Data Latih",
    desc: "Memperkaya variasi dataset latih dengan horizontal flip, rotasi ringan, dan variasi kecerahan.",
    code: `img_flip = cv2.flip(img_resized, 1)\nM = cv2.getRotationMatrix2D((64, 64), angle=10, scale=1.0)\nimg_rot = cv2.warpAffine(img_resized, M, (128, 128))\nimg_bright = np.clip(img_norm * 1.15, 0.0, 1.0)`,
  },
  {
    title: "5. Ekstraksi Fitur (HOG, Histogram HSV, Tekstur LBP)",
    desc: "Mengubah citra menjadi fitur bentuk (HOG), distribusi warna (HSV), dan pola tekstur lokal (LBP).",
    code: `from skimage.feature import hog, local_binary_pattern\n\ngray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)\nhog_feat = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))\nhsv = cv2.cvtColor(img_resized, cv2.COLOR_RGB2HSV)\nhist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()\nlbp = local_binary_pattern(gray, P=8, R=1, method="uniform")\nlbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)\nfeatures = np.concatenate([hog_feat, hist_h, lbp_hist])`,
  },
  {
    title: "6. Train / Test Split (80/20 Stratified)",
    desc: "Membagi data menjadi 80% latih dan 20% uji sambil menjaga proporsi kelas Rapi & Tidak Rapi seimbang.",
    code: `from sklearn.model_selection import train_test_split\n\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=0.20, stratify=y, random_state=42\n)`,
  },
  {
    title: "7. Feature Scaling (StandardScaler)",
    desc: "Menyamakan skala fitur pada data latih (fit_transform) lalu menerapkannya ke data uji (transform).",
    code: `from sklearn.preprocessing import StandardScaler\n\nscaler = StandardScaler()\nX_train_scaled = scaler.fit_transform(X_train)\nX_test_scaled = scaler.transform(X_test)`,
  },
];

document.addEventListener("DOMContentLoaded", () => {
  // 1. Highlight.js initial run
  if (typeof hljs !== "undefined") {
    hljs.highlightAll();
  }

  // 2. Mobile Navbar Toggle
  const navToggle = document.getElementById("nav-toggle");
  const navMenu = document.getElementById("nav-menu");
  if (navToggle && navMenu) {
    navToggle.addEventListener("click", () => {
      const isOpen = navMenu.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });

    navMenu.querySelectorAll(".nav-link").forEach((link) => {
      link.addEventListener("click", () => {
        navMenu.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  // 3. Dark / Light Mode Toggle
  const themeToggle = document.getElementById("theme-toggle");
  const themeIcon = document.getElementById("theme-icon");
  const themeLabel = document.getElementById("theme-label");
  const hljsLight = document.getElementById("hljs-theme-light");
  const hljsDark = document.getElementById("hljs-theme-dark");

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const isDark = theme === "dark";
    if (themeIcon) themeIcon.textContent = isDark ? "☀️" : "🌙";
    if (themeLabel) themeLabel.textContent = isDark ? "Mode Terang" : "Mode Gelap";
    if (hljsLight) hljsLight.disabled = isDark;
    if (hljsDark) hljsDark.disabled = !isDark;
    if (typeof window.refreshChartsTheme === "function") {
      window.refreshChartsTheme();
    }
  }

  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      applyTheme(current === "light" ? "dark" : "light");
    });
  }

  // 4. Reading Progress Bar & Scroll Spy
  const progressBar = document.getElementById("reading-progress-bar");
  const sections = Array.from(document.querySelectorAll(".report-section"));
  const navLinks = Array.from(document.querySelectorAll(".nav-link"));

  function onScroll() {
    const scrollTop = window.scrollY;
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    if (progressBar && docHeight > 0) {
      const pct = Math.min(Math.max((scrollTop / docHeight) * 100, 0), 100);
      progressBar.style.width = `${pct.toFixed(1)}%`;
    }

    let activeId = sections[0]?.id || "";
    const offset = scrollTop + 140;
    for (const sec of sections) {
      if (offset >= sec.offsetTop) {
        activeId = sec.id;
      }
    }

    navLinks.forEach((link) => {
      link.classList.toggle("active", link.dataset.section === activeId);
    });
  }

  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // 5. Reveal Animation on Scroll
  const revealEls = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08 }
    );
    revealEls.forEach((el) => observer.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add("visible"));
  }

  // 6. Stepper Pipeline Interaktif (Bagian 03)
  const stepBtns = document.querySelectorAll(".step-item");
  const stepTitle = document.getElementById("step-detail-title");
  const stepDesc = document.getElementById("step-detail-desc");
  const stepCode = document.getElementById("step-code-block");

  stepBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.step);
      const data = PIPELINE_STEPS[idx];
      if (!data) return;

      stepBtns.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");

      if (stepTitle) stepTitle.textContent = data.title;
      if (stepDesc) stepDesc.textContent = data.desc;
      if (stepCode) {
        stepCode.textContent = data.code;
        stepCode.removeAttribute("data-highlighted");
        if (typeof hljs !== "undefined") hljs.highlightElement(stepCode);
      }
    });
  });

  // 7. Tombol Copy Kode
  document.querySelectorAll(".btn-copy").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetId = btn.dataset.copyTarget;
      const codeEl = document.getElementById(targetId);
      if (!codeEl) return;

      const text = codeEl.textContent || "";
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      const prev = btn.textContent;
      btn.textContent = "✅ Tersalin!";
      setTimeout(() => {
        btn.textContent = prev;
      }, 1500);
    });
  });

  // 8. Ilustrasi Before / After Preprocessing Canvas + Slider
  const canvasBefore = document.getElementById("canvas-before");
  const canvasAfter = document.getElementById("canvas-after");
  const compareOverlay = document.getElementById("compare-overlay");
  const compareDivider = document.getElementById("compare-divider");
  const prepSlider = document.getElementById("prep-slider");
  const prepSliderVal = document.getElementById("prep-slider-val");

  function drawShoeIllustration(ctx, width, height, processed) {
    // Background lantai / grid preprocessing
    ctx.fillStyle = processed ? "#ecfeff" : "#334155";
    ctx.fillRect(0, 0, width, height);

    if (processed) {
      // Grid kotak 128x128 (simulasi sel HOG/spasial)
      ctx.strokeStyle = "rgba(13, 148, 136, 0.22)";
      ctx.lineWidth = 1;
      for (let x = 0; x <= width; x += 38) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
      for (let y = 0; y <= height; y += 38) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
      }
    } else {
      // Simulasi noise pencahayaan & bayangan sebelum preprocessing
      for (let i = 0; i < 220; i++) {
        ctx.fillStyle = i % 2 === 0 ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.12)";
        ctx.fillRect((i * 53) % width, (i * 29) % height, 10, 10);
      }
    }

    // Gambar ilustrasi sepasang sepatu (kiri & kanan)
    const drawSingleShoe = (cx, cy, tilt) => {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(tilt);

      // Sol sepatu
      ctx.fillStyle = processed ? "#0f766e" : "#1e293b";
      ctx.beginPath();
      ctx.roundRect(-85, 22, 175, 24, 10);
      ctx.fill();

      // Badan sepatu
      ctx.fillStyle = processed ? "#0284c7" : "#475569";
      ctx.beginPath();
      ctx.moveTo(-78, 22);
      ctx.lineTo(-70, -34);
      ctx.quadraticCurveTo(-18, -32, 18, -8);
      ctx.quadraticCurveTo(85, -4, 88, 22);
      ctx.closePath();
      ctx.fill();

      // Outline tepi tegas untuk ilustrasi fitur pasca-preprocessing
      if (processed) {
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }

      // Garis tali sepatu
      ctx.strokeStyle = processed ? "#ffffff" : "#94a3b8";
      ctx.lineWidth = 3;
      for (let k = -10; k <= 24; k += 14) {
        ctx.beginPath();
        ctx.moveTo(k, -14 + k * 0.15);
        ctx.lineTo(k + 10, -4 + k * 0.15);
        ctx.stroke();
      }
      ctx.restore();
    };

    drawSingleShoe(width * 0.34, height * 0.54, processed ? 0 : -0.06);
    drawSingleShoe(width * 0.66, height * 0.54, processed ? 0 : 0.05);

    ctx.fillStyle = processed ? "#0f172a" : "#e2e8f0";
    ctx.font = "600 14px Inter, sans-serif";
    ctx.fillText(
      processed
        ? "Normalized [0,1] • Resize 128×128 • Deteksi Tepi Aktif"
        : "Raw Camera Image • Pencahayaan Gelap & Noise",
      18,
      28
    );
  }

  if (canvasBefore && canvasAfter) {
    drawShoeIllustration(canvasBefore.getContext("2d"), canvasBefore.width, canvasBefore.height, false);
    drawShoeIllustration(canvasAfter.getContext("2d"), canvasAfter.width, canvasAfter.height, true);
  }

  if (prepSlider && compareOverlay && compareDivider) {
    const updateSlider = () => {
      const val = Number(prepSlider.value);
      compareOverlay.style.clipPath = `inset(0 0 0 ${val}%)`;
      compareDivider.style.left = `${val}%`;
      if (prepSliderVal) prepSliderVal.textContent = `${val}%`;
    };
    prepSlider.addEventListener("input", updateSlider);
    updateSlider();
  }
});
