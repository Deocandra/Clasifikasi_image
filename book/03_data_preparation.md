# 3. Data Preparation

Tahap *Data Preparation* diimplementasikan pada dua berkas utama proyek: `prepare_dataset.py` (pemindaian, deduplikasi, dan penyimpanan CSV) serta `src/image_features.py` (pra-pemrosesan dan ekstraksi **42 fitur citra**).

## 3.1 Alur Pipeline Pra-pemrosesan

```text
[Citra Mentah (data/raw/)]
        │
        ▼
1. Deduplikasi SHA-256 (388 berkas → 184 citra unik)
        │
        ▼
2. Pembacaan Aman RGB (np.fromfile + cv2.imdecode)
        │
        ▼
3. Resize Seragam 256×256 piksel (cv2.INTER_AREA)
        │
        ▼
4. Konversi Ruang Warna (Grayscale & HSV)
        │
        ▼
5. Ekstraksi 42 Fitur (7 Kelompok Fitur)
        │
        ▼
[Dataset Tabular: data/features_model.csv (184 × 44 kolom)]
```

## 3.2 Pembacaan Aman & Standarisasi Resolusi

Pada sistem operasi Windows, fungsi `cv2.imread()` dapat gagal jika jalur berkas mengandung karakter khusus atau spasi tertentu. Oleh sebab itu, `prepare_dataset.py` membaca byte berkas terlebih dahulu dengan `np.fromfile()`, lalu mendekodenya menggunakan `cv2.imdecode()` dan mengonversinya menjadi format RGB:

```python
def baca_gambar_rgb(file_path: Path) -> np.ndarray | None:
    raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
    bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
```

Selanjutnya fungsi `preprocess_image()` di `src/image_features.py` menyeragamkan seluruh citra menjadi **`256×256` piksel** menggunakan interpolasi `cv2.INTER_AREA` agar perhitungan kepadatan tepi, kontur, dan pita spasial adil untuk seluruh gambar:

```python
def preprocess_image(image_rgb: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    return cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)
```

## 3.3 Ekstraksi 42 Fitur Citra (7 Kelompok)

Setiap citra yang telah berukuran `256×256` diekstraksi menjadi vektor numerik berdimensi **42** melalui fungsi `extract_feature_vector(image_rgb)`:

| No. | Kelompok Fitur | Nama Fitur yang Diekstrak | Jumlah | Tujuan Representasi |
| :-: | :--- | :--- | :-: | :--- |
| 1 | **Canny Edge (Adaptif)** | `edge_density`, `edge_mean`, `edge_std` | 3 | Mengukur kerapatan dan kekuatan tepi objek sepatu |
| 2 | **GLCM Tekstur** | `glcm_contrast`, `glcm_dissimilarity`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation`, `glcm_entropy` | 6 | Mengukur kehalusan, keteraturan, dan kompleksitas tekstur |
| 3 | **Statistik Warna RGB** | `mean_r/g/b`, `std_r/g/b`, `skew_r/g/b` | 9 | Menangkap distribusi intensitas dan kemencengan warna |
| 4 | **Statistik Warna HSV** | `mean_h/s/v`, `std_h/s/v` | 6 | Memisahkan informasi corak (*Hue*), saturasi, dan kecerahan |
| 5 | **Local Binary Pattern (LBP)** | `lbp_0` s.d. `lbp_9` (`P=8`, `R=1`, `uniform`) | 10 | Menangkap pola tekstur mikro lokal yang tahan perubahan cahaya |
| 6 | **Tata Letak Spasial** | `spatial_band_top_density`, `spatial_band_mid_density`, `spatial_band_bot_density`, `spatial_band_density_std` | 4 | Membedakan keteraturan sebaran tepi pada pita atas, tengah, bawah |
| 7 | **Geometri Hough & Kontur** | `hough_line_count`, `hough_line_angle_std`, `contour_count`, `contour_max_area` | 4 | Mengukur banyaknya garis lurus/sejajar serta fragmen kontur |
| | **Total** | | **42** | |

### Ambang Batas Canny Adaptif & Pengaman Numerik

Agar deteksi tepi Canny tetap stabil pada citra terang maupun redup, batas bawah dan atas dihitung otomatis dari median intensitas citra *grayscale*:

```python
def hitung_ambang_canny(gray: np.ndarray) -> tuple[int, int]:
    sigma = 0.33
    median_val = float(np.median(gray))
    lower = int(max(0.0, (1.0 - sigma) * median_val))
    upper = int(min(255.0, (1.0 + sigma) * median_val))
    if lower >= upper:
        lower, upper = 50, 150
    return lower, upper
```

Seluruh hasil fitur juga melewati fungsi penjaga `_aman()` (`np.isfinite`) untuk memastikan tidak ada nilai `NaN` atau `Inf` yang masuk ke `data/features_model.csv`.
