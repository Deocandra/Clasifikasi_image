# Pendahuluan

## Latar Belakang

Pemantauan kerapihan penyimpanan barang di area publik—khususnya rak sepatu di lingkungan kampus, asrama, mushola, maupun toko *retail*—umumnya masih dilakukan secara manual oleh petugas kebersihan atau staf operasional. Proses pemeriksaan manual seperti ini kurang efisien, bersifat subjektif, dan sulit berjalan secara konsisten maupun *real-time*.

Perkembangan bidang *Computer Vision* dan *Machine Learning* memungkinkan proses pemantauan tersebut diotomatisasi melalui analisis citra digital. Kamera web biasa maupun mikrokontroler kamera berbiaya rendah seperti **ESP32-CAM** dapat mengambil foto kondisi rak sepatu, kemudian model klasifikasi citra menentukan apakah kondisi susunan sepatu termasuk kategori **Rapi** atau **Berantakan (Tidak Rapi)**.

## Mengapa Ekstraksi Fitur Citra & Extra Trees Classifier?

Pada dataset berukuran kecil hingga menengah (184 citra unik setelah penghapusan duplikasi), pendekatan *handcrafted feature extraction* yang dipadukan dengan algoritma *ensemble* berbasis pohon keputusan tetap sangat kompetitif dan unggul dari sisi interpretabilitas (*explainability*) serta efisiensi komputasi saat *deployment*.

Dalam proyek ini:
1. Setiap citra diekstraksi menjadi **42 fitur numerik** yang merepresentasikan kerapatan tepi (*Canny Edge*), tekstur (*GLCM* dan *Local Binary Pattern / LBP*), distribusi warna (*RGB* & *HSV*), kepadatan tata letak spasial (*spatial bands*), serta geometri (*Hough Lines* & kontur).
2. Fitur-fitur tersebut dilatih menggunakan **Extra Trees Classifier** (*Extremely Randomized Trees*) dengan optimasi *hyperparameter* `GridSearchCV` di dalam kerangka *Nested 5-Fold Stratified Cross-Validation*.
3. Model terlatih dibungkus ke dalam aplikasi web **Streamlit** dan kontainer **Docker** pada port `8081`, lengkap dengan dukungan unggah gambar, webcam browser, dan kamera **ESP32-CAM (WiFi/IP)**.

## Ringkasan Pencapaian Utama

:::{important} Hasil Evaluasi Aktual (`models/metrics.json`)
- **Total Citra Unik:** 184 citra (`91` Rapi, `93` Berantakan) hasil deduplikasi SHA-256
- **Dimensi Fitur:** 42 fitur dari 7 kelompok ekstraksi citra
- **Akurasi Out-of-Fold (OOF):** **80,43%** (rata-rata per fold: **80,45% ± 4,26%**)
- **Precision / Recall / F1-Score Makro:** **80,50%** / **80,41%** / **80,41%**
- **ROC-AUC:** **87,67%** (`0,8767`)
:::

## Struktur Dokumentasi

Buku dokumentasi proyek ini disusun mengikuti tahapan standar *Data Science* berikut:

1. **Bab 1 — Business Understanding & Problem Framing**: Konteks masalah, tujuan proyek, pemetaan klasifikasi biner, dan batasan sistem.
2. **Bab 2 — Data Understanding: Eksplorasi Dataset**: Sumber data, deduplikasi SHA-256, distribusi kelas, sampel visual, dan analisis kualitas data.
3. **Bab 3 — Data Preparation**: Pra-pemrosesan citra (`256×256` piksel) dan rincian 7 kelompok ekstraksi 42 fitur di `src/image_features.py`.
4. **Bab 4 — Modeling & Evaluasi: Extra Trees**: Cara kerja *Extra Trees*, konfigurasi `GridSearchCV`, metrik evaluasi, *Confusion Matrix*, analisis per *fold*, *Feature Importance*, dan analisis *error*.
5. **Bab 5 — Deployment Aplikasi Web Dashboard**: Implementasi `app.py`, konfigurasi `Dockerfile` & `docker-compose.yml` pada port `8081`, serta integrasi kamera ESP32-CAM.
6. **Bab 6 — Kesimpulan & Rekomendasi Ilmiah**: Jawaban atas tujuan penelitian, keterbatasan, dan saran pengembangan lanjutan.
