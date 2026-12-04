/**
 * main.js
 * Navigasi sticky, scroll spy, dark/light toggle, reading progress,
 * stepper pipeline asli project (prepare_dataset.py & src/image_features.py),
 * tombol copy, dan ilustrasi before/after preprocessing.
 */

const PIPELINE_STEPS = [
  {
    title: "1. Pemindaian & Deduplikasi SHA-256",
    desc: "Membaca file gambar secara aman lintas OS (np.fromfile + cv2.imdecode) dan membuang gambar duplikat identik menggunakan hash SHA-256.",
    code: `def hitung_sha256(file_path: Path) -> str:\n    penghitung_hash = hashlib.sha256()\n    with file_path.open("rb") as f:\n        while blok := f.read(65536):\n            penghitung_hash.update(blok)\n    return penghitung_hash.hexdigest()`,
  },
  {
    title: "2. Resize Seragam ke 256×256 Piksel",
    desc: "Setiap citra masukan diubah ukurannya ke 256×256 piksel menggunakan interpolasi cv2.INTER_AREA agar ekstraksi fitur konsisten.",
    code: `def preprocess_image(image_rgb: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:\n    return cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)`,
  },
  {
    title: "3. Deteksi Tepi Canny Adaptif & Tekstur GLCM",
    desc: "Menghitung ambang Canny otomatis berbasis median (67%–133% median) serta 6 properti matriks GLCM pada jarak 1 piksel.",
    code: `lower, upper = hitung_ambang_canny(gray)\nedges = cv2.Canny(gray, lower, upper)\nglcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)`,
  },
  {
    title: "4. Statistik Warna RGB & HSV",
    desc: "Mengekstraksi mean, standar deviasi, dan skewness pada ruang warna RGB (9 fitur) serta mean dan std pada ruang warna HSV (6 fitur).",
    code: `hsv = cv2.cvtColor(img_resized, cv2.COLOR_RGB2HSV)\n# RGB: mean, std, skew per kanal (9 fitur)\n# HSV: mean & std per kanal H, S, V (6 fitur)`,
  },
  {
    title: "5. Tekstur Local Binary Pattern (LBP)",
    desc: "Menghitung histogram pola biner lokal uniform (P=8, R=1) menghasilkan 10 bin distribusi tekstur mikro.",
    code: `lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")\nhist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)`,
  },
  {
    title: "6. Tata Letak Spasial, Garis Hough & Kontur",
    desc: "Membagi peta tepi Canny menjadi 3 pita horizontal (atas, tengah, bawah) serta mendeteksi garis Hough probabilistik dan kontur objek.",
    code: `lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30, minLineLength=20, maxLineGap=10)\ncontours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`,
  },
  {
    title: "7. Penyimpanan Vektor 42 Fitur ke CSV",
    desc: "Menggabungkan seluruh 42 fitur untuk 184 citra unik dan menyimpannya ke data/features_model.csv untuk pelatihan model.",
    code: `df = pd.DataFrame(rows)\ndf.to_csv("data/features_model.csv", index=False)\nprint("Shape dataset fitur:", df.shape)  # (184, 44 termasuk filename & label)`,
  },
];

document.addEventListener("DOMContentLoaded", () => {
  if (typeof hljs !== "undefined") {
    hljs.highlightAll();
  }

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

  const canvasBefore = document.getElementById("canvas-before");
  const canvasAfter = document.getElementById("canvas-after");
  const compareOverlay = document.getElementById("compare-overlay");
  const compareDivider = document.getElementById("compare-divider");
  const prepSlider = document.getElementById("prep-slider");
  const prepSliderVal = document.getElementById("prep-slider-val");

  function drawShoeIllustration(ctx, width, height, processed) {
    ctx.fillStyle = processed ? "#ecfeff" : "#334155";
    ctx.fillRect(0, 0, width, height);

    if (processed) {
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
      for (let i = 0; i < 220; i++) {
        ctx.fillStyle = i % 2 === 0 ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.12)";
        ctx.fillRect((i * 53) % width, (i * 29) % height, 10, 10);
      }
    }

    const drawSingleShoe = (cx, cy, tilt) => {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(tilt);

      ctx.fillStyle = processed ? "#0f766e" : "#1e293b";
      ctx.beginPath();
      ctx.roundRect(-85, 22, 175, 24, 10);
      ctx.fill();

      ctx.fillStyle = processed ? "#0284c7" : "#475569";
      ctx.beginPath();
      ctx.moveTo(-78, 22);
      ctx.lineTo(-70, -34);
      ctx.quadraticCurveTo(-18, -32, 18, -8);
      ctx.quadraticCurveTo(85, -4, 88, 22);
      ctx.closePath();
      ctx.fill();

      if (processed) {
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }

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
        ? "Resize 256×256 • Canny Edge + Grid Spasial Aktif"
        : "Citra Mentah Kamera • Pencahayaan & Noise Asli",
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
