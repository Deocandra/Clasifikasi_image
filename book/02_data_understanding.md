# 2. Data Understanding: Eksplorasi Dataset

## 2.1 Sumber & Akuisisi Dataset

Dataset citra pada proyek ini dikumpulkan langsung di lingkungan kampus dan disimpan pada direktori `data/raw/` dengan dua subdirektori label:
- `data/raw/berantakan/` — berisi citra kondisi sepatu berserakan / tidak teratur.
- `data/raw/rapi/` — berisi citra kondisi sepatu tersusun sejajar dan terorganisir.

Format berkas yang didukung oleh `prepare_dataset.py` meliputi `.jpg`, `.jpeg`, `.png`, dan `.webp`.

## 2.2 Pembersihan Duplikasi dengan SHA-256

Saat pemindaian awal (`prepare_dataset.py`), ditemukan banyak berkas gambar yang identik secara biner akibat pengumpulan ganda. Untuk mencegah *data leakage* (citra yang sama muncul di data latih sekaligus data uji), setiap file dihitung sidik jari kriptografinya menggunakan **SHA-256**:

- **Total kandidat awal:** 388 berkas citra mentah
- **Duplikat terdeteksi & dihapus:** 204 berkas
- **Total citra unik bersih:** **184 citra**

## 2.3 Distribusi Kelas Dataset

Setelah proses deduplikasi selesai, distribusi akhir dataset yang digunakan pada pelatihan dan evaluasi adalah sebagai berikut:

| Kelas | Label Numerik | Jumlah Citra Unik | Proporsi (%) |
| :--- | :---: | :---: | :---: |
| **Berantakan (Tidak Rapi)** | `0` | 93 | 50,54% |
| **Rapi** | `1` | 91 | 49,46% |
| **Total** | — | **184** | **100,00%** |

Distribusi antar kelas tergolong **sangat seimbang** (selisih hanya 2 citra), sehingga model tidak mengalami bias berat ke salah satu kelas mayoritas.

## 2.4 Contoh Visual Dataset

Berikut contoh citra asli dari masing-masing kelas yang digunakan dalam dataset proyek:

::::{grid} 2
:gutter: 3

:::{grid-item-card} 🟢 Kelas: Rapi (Sampel #1)
![Contoh sepatu rapi 1](images/rapi_1.jpg)
Sepatu berpasangan sejajar dan tertata rapi pada rak.
:::

:::{grid-item-card} 🟢 Kelas: Rapi (Sampel #2)
![Contoh sepatu rapi 2](images/rapi_2.jpg)
Susunan teratur dengan orientasi dan jarak yang konsisten.
:::

:::{grid-item-card} 🔴 Kelas: Berantakan / Tidak Rapi (Sampel #1)
![Contoh sepatu tidak rapi 1](images/tidak_rapi_1.jpg)
Posisi sepatu acak, tersebar, dan tidak sejajar.
:::

:::{grid-item-card} 🔴 Kelas: Berantakan / Tidak Rapi (Sampel #2)
![Contoh sepatu tidak rapi 2](images/tidak_rapi_2.jpg)
Sepatu menumpuk tidak beraturan di luar barisan.
:::
::::

## 2.5 Analisis Kualitas Data

Beberapa temuan penting dari eksplorasi data citra:
1. **Variasi Resolusi & Orientasi:** Foto yang diambil dari kamera berbeda memiliki dimensi piksel bervariasi, sehingga wajib diseragamkan ke `256×256` piksel sebelum ekstraksi fitur.
2. **Variasi Pencahayaan:** Perbedaan intensitas cahaya ruangan (terang vs redup) dapat memengaruhi deteksi tepi tetap (*fixed threshold*). Oleh karena itu, modul `src/image_features.py` menerapkan **ambang batas Canny adaptif berbasis median**.
3. **Risiko *Overfitting* pada Sampel Kecil:** Karena jumlah data bersih hanya 184 citra, evaluasi tidak boleh mengandalkan satu kali *train/test split* biasa, melainkan harus menggunakan *Stratified K-Fold Cross-Validation*.
