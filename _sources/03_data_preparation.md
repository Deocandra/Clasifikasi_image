# 03. Data Preparation

Tahap *Data Preparation* mengubah citra mentah menjadi vektor fitur numerik yang siap dilatih oleh *Extra Trees Classifier*.

## Alur Pipeline Data Preparation

```text
Load Gambar ──▶ Resize (mis. 128×128 / 256×256) ──▶ Normalisasi [0, 1]
     │
     ▼
Augmentasi Data Latih (Flip, Rotasi, Brightness)
     │
     ▼
Ekstraksi Fitur (HOG / Canny, Histogram HSV, Tekstur LBP & GLCM)
     │
     ▼
Train / Test Split (80/20 Stratified) ──▶ Feature Scaling (StandardScaler)
```

:::{note} Kesesuaian dengan Kode Proyek (`src/image_features.py` & `prepare_dataset.py`)
Pada kode produksi di workspace ini, citra dibersihkan terlebih dahulu dengan **SHA-256**, diubah ukurannya menjadi **`256×256` piksel**, lalu diekstraksi menjadi **42 fitur** (Canny Edge, GLCM, RGB, HSV, LBP, tata letak spasial, serta Hough & kontur) dan dievaluasi dengan *Nested 5-Fold Stratified CV*. Di bawah ini disajikan alur standar lengkap beserta contoh kode Python yang dapat langsung diadaptasi.
:::

## Penjelasan & Kode Tiap Langkah

### 1. Load Gambar (Aman terhadap Jalur Berkas & Format RGB)
Membaca citra dari direktori kelas dan mengonversinya ke format warna `RGB` agar urutan kanal seragam.

```python
import cv2
import numpy as np
from pathlib import Path

def load_image_rgb(file_path: Path) -> np.ndarray:
    """Membaca citra dari disk secara aman dan mengonversi BGR -> RGB."""
    raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
    bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
```

### 2. Resize Ukuran Seragam
Menyeragamkan resolusi citra (misalnya `128×128` untuk eksperimen cepat atau `256×256` pada implementasi proyek) menggunakan interpolasi `cv2.INTER_AREA`.

```python
TARGET_SIZE = (128, 128)  # Di src/image_features.py menggunakan (256, 256)
img_resized = cv2.resize(img_rgb, TARGET_SIZE, interpolation=cv2.INTER_AREA)
```

### 3. Normalisasi Intensitas Piksel
Menskalakan rentang nilai piksel dari `[0, 255]` menjadi `[0.0, 1.0]` bertipe `float32` untuk menjaga stabilitas perhitungan numerik.

```python
img_norm = img_resized.astype(np.float32) / 255.0
```

### 4. Augmentasi Data Latih (Flip, Rotasi, Brightness)
Menambah keragaman data latih secara sintetis agar model lebih tahan terhadap perubahan orientasi dan pencahayaan. *(Hanya diterapkan pada data latih, bukan data uji.)*

```python
def augment_image(img_rgb: np.ndarray) -> list[np.ndarray]:
    """Menghasilkan variasi flip horizontal, rotasi ringan, dan kecerahan."""
    h, w = img_rgb.shape[:2]
    img_flip = cv2.flip(img_rgb, 1)

    rot_matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle=10, scale=1.0)
    img_rot = cv2.warpAffine(img_rgb, rot_matrix, (w, h))

    img_bright = np.clip(img_rgb.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
    return [img_rgb, img_flip, img_rot, img_bright]
```

### 5. Ekstraksi Fitur (HOG, Histogram HSV, & Tekstur LBP)
Mengubah citra 2D/3D menjadi vektor fitur 1D yang merepresentasikan bentuk tepi (**HOG**) {cite}`dalal2005histograms`, distribusi warna (**HSV**), dan pola tekstur mikro (**LBP**) {cite}`ojala2002multiresolution`.

```python
from skimage.feature import hog, local_binary_pattern

def extract_features(img_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 1) HOG (Histogram of Oriented Gradients) untuk struktur tepi
    hog_feat = hog(
        gray, orientations=9, pixels_per_cell=(16, 16),
        cells_per_block=(2, 2), feature_vector=True
    )

    # 2) Histogram Warna HSV (Hue & Saturation)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_h = hist_h / (hist_h.sum() + 1e-7)

    # 3) Local Binary Pattern (LBP) untuk tekstur permukaan
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)

    return np.concatenate([hog_feat, hist_h, lbp_hist])
```

### 6. Train / Test Split (80/20 Stratified)
Membagi data fitur menjadi 80% data latih dan 20% data uji secara *stratified* agar proporsi kelas **Rapi** dan **Tidak Rapi** tetap seimbang pada kedua himpunan.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
```

### 7. Feature Scaling (`StandardScaler`)
Menyamakan skala nilai antar-fitur menggunakan parameter mean & standar deviasi dari data latih (`fit_transform` di `X_train`, lalu `transform` di `X_test`).

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

## Visualisasi Sebelum & Sesudah Preprocessing

:::{figure} images/preprocessing_before_after.png
:name: fig-prep-before-after
:width: 95%
Perbandingan citra asli, hasil resize standar, dan peta gradien/tepi sebelum ekstraksi fitur.
:::
