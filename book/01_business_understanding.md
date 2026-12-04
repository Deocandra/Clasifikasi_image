# 1. Business Understanding & Problem Framing

## 1.1 Konteks Bisnis & Urgensi Masalah

Pengelolaan kerapihan rak sepatu sering dianggap sepele, padahal sangat berpengaruh terhadap kenyamanan, estetika, dan efisiensi operasional di berbagai lingkungan:

- **Area Kampus, Asrama & Fasilitas Ibadah:** Area dengan lalu lintas pengguna tinggi sering mengalami penumpukan sepatu yang berserakan di luar rak. Pemantauan manual membutuhkan inspeksi berulang oleh petugas.
- **Toko Retail & Rak Display Sepatu:** Tata letak rak yang tidak rapi dapat menurunkan daya tarik visual produk serta memperlambat pencarian ukuran sepatu.
- **Laundry Sepatu & Quality Control (QC):** Sebelum sepatu dikemas atau diserahkan kembali ke pelanggan, pengecekan visual membantu memastikan sepatu sudah berpasangan sejajar dan tertata rapi.

Pemanfaatan sistem klasifikasi citra otomatis memungkinkan kondisi rak dipantau melalui tangkapan kamera secara cepat, objektif, dan terukur.

## 1.2 Rumusan Masalah

1. Bagaimana merancang *pipeline* pra-pemrosesan dan ekstraksi fitur citra digital yang mampu membedakan kondisi sepatu **Rapi** dan **Berantakan (Tidak Rapi)** meskipun terdapat variasi pencahayaan?
2. Bagaimana performa model **Extra Trees Classifier** dalam mengklasifikasikan citra kerapihan sepatu ketika dievaluasi secara ketat pada dataset berukuran kecil-menengah?
3. Fitur visual apa saja (tepi, tekstur, warna, tata letak spasial, atau geometri) yang paling dominan menentukan kerapihan sepatu?
4. Bagaimana men-deploy model tersebut sebagai aplikasi web dashboard berbasis **Docker** (port `8081`) yang mendukung unggah file, webcam, serta modul kamera **ESP32-CAM**?

## 1.3 Tujuan & Manfaat Proyek

### Tujuan
1. Membersihkan dataset citra mentah dari duplikasi file menggunakan *hashing* **SHA-256** dan mengekstraksi **42 fitur citra digital** yang terstruktur.
2. Melatih dan mengevaluasi model **Extra Trees Classifier** menggunakan *Nested 5-Fold Stratified Cross-Validation* dan `GridSearchCV`.
3. Mengidentifikasi fitur paling berpengaruh melalui skor *feature importance*.
4. Membangun aplikasi web interaktif **Streamlit** yang dikemas dengan **Dockerfile** dan **Docker Compose** pada port `8081`.

### Manfaat
- Mengurangi subjektivitas penilaian kerapihan dengan skor probabilitas (*confidence score*).
- Menghasilkan model yang sangat ringan saat inferensi sehingga dapat berjalan pada server CPU standar tanpa GPU khusus.
- Siap dihubungkan ke perangkat *edge* berbiaya rendah seperti **ESP32-CAM** melalui jaringan WiFi lokal.

## 1.4 Problem Framing

| Komponen | Spesifikasi Proyek |
| :--- | :--- |
| **Tipe Permasalahan** | *Supervised Binary Image Classification* |
| **Input Model** | Citra digital RGB (`.jpg`, `.jpeg`, `.png`) yang diubah menjadi 42 fitur tabular |
| **Target / Output** | Kelas `berantakan` (`0` / Tidak Rapi) dan `rapi` (`1` / Rapi) beserta probabilitas |
| **Algoritma Utama** | `ExtraTreesClassifier` (*Scikit-Learn*) |
| **Metrik Keberhasilan** | *Accuracy*, *Precision Makro*, *Recall Makro*, *F1-Score Makro*, dan *ROC-AUC* |

## 1.5 Batasan Masalah & Asumsi

:::{note} Batasan & Asumsi Sistem
1. Klasifikasi berfokus pada dua kondisi biner: **Rapi** dan **Berantakan (Tidak Rapi)** pada level keseluruhan gambar (*image-level classification*).
2. Pendekatan menggunakan *handcrafted feature extraction* (42 fitur) dan belum melakukan deteksi *bounding box* per satuan sepatu.
3. Citra masukan diasumsikan menampilkan area rak/susunan sepatu secara utuh dengan pencahayaan yang cukup agar tepi dan tekstur dapat diekstraksi.
:::
