# 01. Business Understanding & Problem Framing

## Latar Belakang Bisnis

Kerapihan penataan sepatu memiliki dampak langsung terhadap kenyamanan, efisiensi operasional, serta citra profesional di berbagai sektor:

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} 🏬 Toko Retail & Rak Display
Menjaga rak pajangan sepatu selalu sejajar dan tertata menarik bagi pengunjung tanpa memerlukan pengecekan visual terus-menerus oleh pramuniaga.
:::

:::{grid-item-card} 📦 Gudang & Penyimpanan
Memastikan penataan kotak maupun pasang sepatu di rak logistik atau asrama tertib sehingga memudahkan pencarian dan audit area.
:::

:::{grid-item-card} 🧼 Laundry Sepatu & Quality Control
Melakukan verifikasi akhir (*quality control*) bahwa sepatu yang telah selesai dicuci tertata berpasangan, rapi, dan siap dikemas ke pelanggan.
:::
::::

## Rumusan Masalah, Tujuan & Manfaat

| Aspek | Uraian |
| :--- | :--- |
| **Rumusan Masalah** | 1. Bagaimana mengekstraksi fitur visual yang representatif untuk membedakan citra sepatu **Rapi** dan **Tidak Rapi**?<br>2. Bagaimana melatih model **Extra Trees Classifier** agar memiliki generalisasi baik pada dataset citra berukuran kecil-menengah?<br>3. Bagaimana mengintegrasikan model ke dalam aplikasi web dashboard yang mudah di-deploy? |
| **Tujuan Proyek** | 1. Membangun *pipeline* pra-pemrosesan dan ekstraksi fitur citra sepatu yang terstruktur.<br>2. Mengoptimasi dan mengevaluasi algoritma **Extra Trees Classifier** dengan metrik klasifikasi biner.<br>3. Menyediakan aplikasi dashboard web berbasis Streamlit & Docker pada port `8081`. |
| **Manfaat** | 1. Menghilangkan subjektivitas inspeksi manual dengan skor probabilitas yang konsisten.<br>2. Mempercepat pemantauan kerapihan secara otomatis melalui kamera maupun unggahan foto.<br>3. Memberikan solusi ringan yang berjalan di CPU tanpa membutuhkan GPU khusus. |

## Problem Framing

:::{note} Pemetaan Permasalahan Machine Learning
| Elemen | Definisi Proyek |
| :--- | :--- |
| **Tipe Tugas** | *Supervised Binary Image Classification* |
| **Input** | Citra digital RGB (`.jpg`, `.jpeg`, `.png`) yang memuat susunan sepatu |
| **Output** | Label kelas **`Rapi`** atau **`Tidak Rapi`** (`berantakan`) beserta *confidence score* |
| **Algoritma** | *Extra Trees Classifier* (`sklearn.ensemble.ExtraTreesClassifier`) |
| **Metrik Sukses** | *Accuracy*, *Precision Makro*, *Recall Makro*, *F1-Score Makro*, dan *ROC-AUC* (target $\ge 80\%$) |
:::

## Batasan Masalah & Asumsi

:::{warning} Batasan & Asumsi Sistem
**Batasan:**
- Klasifikasi dibatasi pada dua kelas biner (**Rapi** vs **Tidak Rapi**) pada tingkat keseluruhan citra (*whole-image classification*), belum melakukan deteksi *bounding box* per pasang sepatu.
- Sistem menggunakan fitur citra *handcrafted* (tepi, tekstur, warna, tata letak spasial) dan model tabular *Extra Trees*.

**Asumsi:**
- Foto diambil dengan jarak dan pencahayaan yang wajar sehingga bentuk sepatu tampak jelas.
- Kelas **Rapi** ditandai oleh posisi sejajar, tali terikat/tertata, dan area bersih; sedangkan **Tidak Rapi** ditandai oleh posisi acak, tersebar, bertumpuk, atau tali terlepas.
:::
