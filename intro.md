# Klasifikasi Kerapihan Sepatu Menggunakan Citra Digital

Selamat datang di dokumentasi proyek **Klasifikasi Kerapihan Sepatu Menggunakan Citra (*Image Classification*)** berbasis algoritma **Extra Trees Classifier** (*Extremely Randomized Trees*) {cite}`geurts2006extremely`.

:::{admonition} Ringkasan Proyek
:class: tip
- **Topik:** Klasifikasi citra biner kondisi penataan sepatu (**Rapi** vs **Tidak Rapi / Berantakan**).
- **Algoritma Utama:** `ExtraTreesClassifier` (*Scikit-Learn*) dengan ekstraksi fitur citra digital.
- **Hasil Evaluasi Utama (*Nested 5-Fold Stratified CV*):** Akurasi OOF **80,43%**, *Precision* Makro **80,50%**, *Recall* Makro **80,41%**, *F1-Score* Makro **80,41%**, dan *ROC-AUC* **87,67%** pada 184 citra unik.
- **Deployment:** Dashboard web interaktif **Streamlit** di dalam kontainer **Docker** (port `8081`) dengan dukungan unggah gambar, webcam browser, dan kamera **ESP32-CAM**.
:::

## Latar Belakang Singkat

Penilaian kerapihan penataan sepatu di area publik seperti toko *retail*, rak *display*, gudang, *laundry* sepatu, hingga asrama umumnya masih mengandalkan pemeriksaan manual oleh staf. Cara manual memakan waktu, tidak konsisten antar-pengamat, dan sulit dijalankan secara berkesinambungan.

Melalui pendekatan *Computer Vision* dan *Machine Learning*, citra area sepatu dapat diekstraksi menjadi fitur visual terukur (tepi, tekstur, warna, dan tata letak spasial) untuk diklasifikasikan secara otomatis oleh model **Extra Trees Classifier**.

## Peta Struktur Laporan

Penomoran bab berikut mengikuti kerangka laporan proyek (`01`–`04` lalu `08`–`09`):

| Bab | Judul Bagian | Fokus Pembahasan |
| :---: | :--- | :--- |
| **01** | [Business Understanding & Problem Framing](01_business_understanding.md) | Urgensi bisnis, rumusan masalah, tujuan, *problem framing*, dan batasan |
| **02** | [Data Understanding: Eksplorasi Dataset](02_data_understanding.md) | Deskripsi dataset, distribusi kelas, galeri contoh, dan kualitas data |
| **03** | [Data Preparation](03_data_preparation.md) | *Pipeline* pra-pemrosesan citra, augmentasi, ekstraksi fitur, dan *scaling* |
| **04** | [Modeling & Evaluasi: Extra Trees](04_modeling_evaluasi.md) | Konsep *Extra Trees*, *hyperparameter*, metrik, *confusion matrix*, & analisis *error* |
| **08** | [Deployment: Aplikasi Web Dashboard](08_deployment.md) | Arsitektur sistem, dashboard Streamlit, Docker port `8081`, & opsi *hosting* |
| **09** | [Kesimpulan & Rekomendasi Ilmiah](09_kesimpulan.md) | Kesimpulan penelitian, keterbatasan, pengembangan lanjutan, & pustaka |
