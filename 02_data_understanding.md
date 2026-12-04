# 02. Data Understanding: Eksplorasi Dataset

## Deskripsi Dataset

Dataset citra sepatu pada proyek ini dikumpulkan secara langsung di lingkungan kampus (`data/raw/`) untuk merepresentasikan kondisi nyata rak sepatu yang tertata **Rapi** dan yang **Tidak Rapi (Berantakan)**.

:::{note} Penanda Data Asli & Placeholder
Data jumlah citra unik (`184` citra: `91` Rapi dan `93` Tidak Rapi) bersumber langsung dari keluaran skrip `prepare_dataset.py` dan `models/metrics.json`. Apabila Anda mengganti dataset baru, perbarui angka pada tabel di bawah bertanda `[GANTI DENGAN HASIL ASLI]`.
:::

## Tabel Ringkasan Statistik Dataset

| Atribut Dataset | Keterangan / Nilai |
| :--- | :--- |
| **Sumber Dataset** | Koleksi citra primer lingkungan kampus (`data/raw/`) |
| **Total Berkas Mentah Awal** | 388 berkas (sebelum pembersihan duplikasi) |
| **Duplikat Dihapus (SHA-256)** | 204 berkas identik |
| **Total Citra Unik Bersih** | **184 citra** *(ubah jika melatih dataset baru: `[GANTI DENGAN HASIL ASLI]`)* |
| **Kelas Target** | 2 kelas: `Tidak Rapi` / `berantakan` (**93 citra**, 50,54%) dan `Rapi` (**91 citra**, 49,46%) |
| **Format Berkas** | `.jpg`, `.jpeg`, `.png` |
| **Resolusi Asli** | Beragam antar kamera, kemudian diseragamkan saat pra-pemrosesan (`256×256` px di `src/image_features.py`) |

## Grafik Distribusi Kelas

:::{figure} images/class_distribution.png
:name: fig-class-distribution
:width: 92%
Distribusi jumlah dan proporsi citra kelas Tidak Rapi (93) dan Rapi (91) pada dataset bersih.
:::

## Galeri Contoh Gambar Tiap Kelas

Gambar contoh di bawah tersimpan pada folder `images/` dan dapat langsung diganti dengan sampel lain dari dataset Anda bila diperlukan:

::::{grid} 2
:gutter: 3

:::{grid-item-card} 🟢 Kelas: Rapi — Sampel #1
![Contoh sepatu rapi 1](images/rapi_1.jpg)
Susunan sepatu sejajar, tali tertata, dan ruang sekitar bersih.
:::

:::{grid-item-card} 🟢 Kelas: Rapi — Sampel #2
![Contoh sepatu rapi 2](images/rapi_2.jpg)
Orientasi sepatu seragam dan tersusun rapi pada rak.
:::

:::{grid-item-card} 🔴 Kelas: Tidak Rapi — Sampel #1
![Contoh sepatu tidak rapi 1](images/tidak_rapi_1.jpg)
Posisi sepatu acak, arah tidak seragam, dan keluar dari barisan.
:::

:::{grid-item-card} 🔴 Kelas: Tidak Rapi — Sampel #2
![Contoh sepatu tidak rapi 2](images/tidak_rapi_2.jpg)
Sepatu tersebar berantakan dan sebagian saling bertumpuk.
:::
::::

## Analisis Kualitas Data

| Aspek Kualitas Data | Temuan & Penanganan pada Proyek |
| :--- | :--- |
| **Class Imbalance** | Rasio kelas sangat seimbang (`50,54%` vs `49,46%`). Tetap diterapkan *stratified cross-validation* dan `class_weight="balanced"` agar model adil. |
| **Variasi Pencahayaan** | Kondisi cahaya ruangan beragam (terang hingga redup/berbayang), sehingga diterapkan deteksi tepi *Canny* dengan ambang batas adaptif berbasis median serta fitur ruang warna HSV. |
| **Sudut Pengambilan & Latar** | Sudut foto depan/atas dan latar ubin/rak yang bervariasi ditangani dengan fitur tata letak spasial 3 pita horizontal dan statistik tekstur *Local Binary Pattern* (LBP). |
| **Noise & Duplikasi** | Ditemukan **204 file duplikat** pada data mentah; seluruh duplikat dibersihkan menggunakan sidik jari kriptografi **SHA-256** sebelum ekstraksi fitur agar tidak terjadi kebocoran data (*data leakage*). |
