# KLASIFIKASI KERAPIAN RAK SEPATU MENGGUNAKAN *EXTRA TREES CLASSIFIER* BERBASIS EKSTRAKSI FITUR CITRA DIGITAL

**[PERLU DIISI: Nama Penulis Pertama]**¹\*, **[PERLU DIISI: Nama Penulis Kedua]**¹, **[PERLU DIISI: Nama Penulis Ketiga]**¹

¹) [PERLU DIISI: Nama Program Studi], [PERLU DIISI: Nama Institusi], [PERLU DIISI: Kota], Indonesia

\*e-mail korespondensi: [PERLU DIISI: email@domain.com]

---

> **Diterima:** [PERLU DIISI] — **Direvisi:** [PERLU DIISI] — **Diterima:** [PERLU DIISI]

---

## ABSTRAK

Kerapian penyimpanan sepatu pada rak merupakan salah satu indikator kedisiplinan yang sulit dipantau secara otomatis di lingkungan kampus. Penelitian ini mengusulkan sistem klasifikasi citra untuk membedakan kondisi rak sepatu yang rapi dan berantakan menggunakan pendekatan *computer vision* berbasis ekstraksi fitur dan *machine learning* klasik. Dataset yang digunakan terdiri atas 184 citra unik yang dikumpulkan di lingkungan kampus, terbagi menjadi 93 citra kelas *berantakan* dan 91 citra kelas *rapi*. Setiap citra diubah ukurannya menjadi 256×256 piksel dan dikonversi ke format *grayscale* sebelum diekstraksi menjadi 42 vektor fitur yang mencakup tujuh kelompok: *Canny edge* (3 fitur), *Gray Level Co-occurrence Matrix* (GLCM, 6 fitur), statistik warna RGB (9 fitur), statistik warna HSV (6 fitur), *Local Binary Pattern* (LBP, 10 fitur), tata letak spasial (4 fitur), serta garis *Hough* dan kontur geometris (4 fitur). Algoritma klasifikasi yang digunakan adalah *Extra Trees Classifier* dengan pencarian *hyperparameter* menggunakan *GridSearchCV* berpola *nested cross-validation* 5-*fold* berlapis. Hasil evaluasi menunjukkan akurasi *out-of-fold* sebesar **80,43%**, *precision* makro **80,50%**, *recall* makro **80,41%**, *F1-score* makro **80,41%**, dan *ROC-AUC* **87,67%**. Fitur yang paling berpengaruh adalah histogram LBP (*lbp_3*) dan rerata komponen *hue* (*mean_h*). Sistem ini berpotensi diintegrasikan ke dalam aplikasi berbasis web untuk pemantauan kerapian secara otomatis.

**Kata Kunci:** *Extra Trees Classifier*, ekstraksi fitur citra, *Local Binary Pattern*, klasifikasi citra, *machine learning*

---

## I. PENDAHULUAN

Pemantauan kerapian penyimpanan barang di lingkungan publik, khususnya rak sepatu di area kampus, merupakan tantangan yang umumnya diselesaikan secara manual oleh petugas kebersihan atau staf keamanan. Proses pemantauan manual ini tidak efisien, tidak konsisten, dan tidak mampu berjalan secara *real-time*. Kemajuan pesat dalam bidang *computer vision* dan *machine learning* membuka peluang untuk mengotomatiskan proses tersebut melalui analisis citra digital.

Klasifikasi citra (*image classification*) merupakan salah satu tugas utama dalam *computer vision* yang bertujuan untuk menetapkan label kategori pada suatu citra berdasarkan konten visualnya [CARI REFERENSI: image classification survey]. Berbagai pendekatan telah dikembangkan, mulai dari *handcrafted feature extraction* yang mengandalkan pengetahuan domain, hingga pendekatan berbasis *deep learning* yang mengekstraksi fitur secara otomatis dari data. Meskipun *deep learning* telah menunjukkan performa tinggi pada dataset berukuran besar, pendekatan berbasis fitur tradisional tetap relevan dan lebih mudah diinterpretasikan (*interpretable*) pada dataset berukuran kecil hingga menengah [CARI REFERENSI: traditional vs deep learning small dataset].

Penelitian ini berfokus pada masalah klasifikasi kondisi rak sepatu—apakah tersusun **rapi** atau **berantakan**—menggunakan citra yang diambil di lingkungan kampus. Permasalahan utama yang dihadapi meliputi: (1) variasi pencahayaan dan sudut pengambilan gambar yang tidak terkontrol, (2) kesamaan tekstur antara sepatu yang berdekatan, dan (3) keterbatasan jumlah data yang tersedia. Untuk mengatasi tantangan ini, pendekatan berbasis ekstraksi fitur multi-aspek dikombinasikan dengan algoritma *ensemble* berbasis pohon keputusan, yaitu *Extra Trees Classifier* [CARI REFERENSI: Geurts Extra Trees 2006].

Tujuan penelitian ini adalah:
1. Membangun *pipeline* ekstraksi fitur citra yang komprehensif dari citra rak sepatu,
2. Melatih dan mengevaluasi model *Extra Trees Classifier* dengan validasi silang berlapis (*nested cross-validation*),
3. Mengidentifikasi fitur yang paling berpengaruh dalam membedakan kondisi rapi dan berantakan.

Kontribusi utama penelitian ini adalah penyusunan 42 fitur multi-kelompok yang menggabungkan informasi tepi, tekstur, warna, dan tata letak spasial, serta evaluasi komprehensif menggunakan skema *nested 5-fold stratified cross-validation* yang menghasilkan estimasi performa model yang lebih tidak bias.

Paper ini disusun sebagai berikut: Bagian II menguraikan landasan teori dan tinjauan pustaka, Bagian III menjelaskan metodologi penelitian secara rinci, Bagian IV menyajikan hasil eksperimen dan pembahasan, dan Bagian V menarik kesimpulan serta saran pengembangan.

---

## II. METODE PENELITIAN

### A. Dataset

Dataset yang digunakan dalam penelitian ini terdiri atas **184 citra unik** yang dikumpulkan langsung oleh tim peneliti di lingkungan kampus. Citra-citra tersebut dibagi menjadi dua kelas:
- **Berantakan** (*messy*): 93 citra
- **Rapi** (*neat*): 91 citra

Distribusi kelas tergolong seimbang (*balanced*), dengan rasio 50,54% berbanding 49,46%. Sebelum digunakan, citra diverifikasi menggunakan sidik jari kriptografi *SHA-256* untuk mendeteksi dan menghapus duplikat. Proses deduplikasi berhasil menghapus **204 citra duplikat** dari kumpulan data mentah sehingga tersisa 184 citra unik.

| Kelas | Jumlah Citra |
|---|---|
| Berantakan | 93 |
| Rapi | 91 |
| **Total** | **184** |

**Tabel 1.** Distribusi dataset citra rak sepatu.

### B. Pra-pemrosesan Citra

Setiap citra menjalani tahapan pra-pemrosesan berikut sebelum ekstraksi fitur:

1. **Pembacaan citra:** Citra dibaca menggunakan `numpy.fromfile()` dan `cv2.imdecode()` untuk kompatibilitas path Windows yang mengandung karakter non-ASCII.
2. **Konversi ukuran (*resize*):** Citra diubah ukurannya menjadi **256 × 256 piksel** menggunakan interpolasi `INTER_AREA` pada `OpenCV`.
3. **Konversi *grayscale*:** Citra warna dikonversi ke *grayscale* menggunakan `cv2.cvtColor()` dengan kode `COLOR_BGR2GRAY`.
4. **Normalisasi intensitas:** Nilai piksel dinormalisasi ke rentang [0, 1] dengan membagi nilai piksel dengan 255,0.

### C. Ekstraksi Fitur

Dari setiap citra diekstraksi **42 fitur** yang dikelompokkan menjadi tujuh kelompok seperti diuraikan pada Tabel 2.

**Tabel 2.** Kelompok fitur dan deskripsinya.

| No. | Kelompok Fitur | Fitur | Jumlah |
|---|---|---|---|
| 1 | *Canny Edge* | `edge_density`, `edge_mean`, `edge_std` | 3 |
| 2 | GLCM (*Gray Level Co-occurrence Matrix*) | `contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `entropy` | 6 |
| 3 | Statistik Warna RGB | `mean_r/g/b`, `std_r/g/b`, `skew_r/g/b` | 9 |
| 4 | Statistik Warna HSV | `mean_h/s/v`, `std_h/s/v` | 6 |
| 5 | *Local Binary Pattern* (LBP) | `lbp_0` s.d. `lbp_9` | 10 |
| 6 | Tata Letak Spasial | `spatial_band_top/mid/bot_density`, `spatial_band_density_std` | 4 |
| 7 | Garis *Hough* & Kontur | `hough_line_count`, `hough_line_angle_std`, `contour_count`, `contour_max_area` | 4 |
| | **Total** | | **42** |

#### 1) Deteksi Tepi *Canny*

Deteksi tepi *Canny* [CARI REFERENSI: Canny 1986] diterapkan pada citra *grayscale* yang telah dinormalisasi dengan ambang batas (*threshold*) bawah 50 dan atas 150. Dari peta tepi yang dihasilkan, diekstraksi tiga fitur: kepadatan tepi (*edge density*), rerata intensitas piksel tepi (*edge mean*), dan standar deviasi intensitas piksel tepi (*edge std*).

#### 2) *Gray Level Co-occurrence Matrix* (GLCM)

GLCM [CARI REFERENSI: Haralick 1973] merupakan matriks statistik yang merepresentasikan frekuensi kemunculan pasangan nilai piksel pada jarak dan sudut tertentu. Penelitian ini menggunakan jarak 1 piksel dan sudut 0°. Dari matriks GLCM diekstraksi enam fitur tekstur:

- **Kontras (*Contrast*):** $\sum_{i,j} (i-j)^2 \cdot p(i,j)$
- **Disimilaritas (*Dissimilarity*):** $\sum_{i,j} |i-j| \cdot p(i,j)$
- **Homogenitas (*Homogeneity*):** $\sum_{i,j} \frac{p(i,j)}{1+|i-j|}$
- **Energi (*Energy*):** $\sqrt{\sum_{i,j} p(i,j)^2}$
- **Korelasi (*Correlation*):** $\sum_{i,j} \frac{(i-\mu_i)(j-\mu_j) \cdot p(i,j)}{\sigma_i \sigma_j}$
- **Entropi (*Entropy*):** $-\sum_{i,j} p(i,j) \log(p(i,j))$

di mana $p(i,j)$ adalah probabilitas kemunculan pasangan piksel $(i,j)$.

#### 3) Statistik Warna RGB dan HSV

Dari setiap saluran warna RGB dan HSV diekstraksi statistik deskriptif: rerata (*mean*), standar deviasi (*standard deviation*), dan kemiringan (*skewness*). Ruang warna HSV (*Hue*, *Saturation*, *Value*) dikonversi menggunakan `cv2.cvtColor(img, cv2.COLOR_BGR2HSV)`.

#### 4) *Local Binary Pattern* (LBP)

*Local Binary Pattern* [CARI REFERENSI: Ojala 2002] adalah operator tekstur lokal yang membandingkan setiap piksel dengan tetangga-tetangganya di sekitar lingkaran berradius $R$ dengan $P$ titik pengambilan sampel. Nilai biner dihasilkan berdasarkan apakah nilai tetangga lebih besar atau lebih kecil dari nilai piksel pusat. Penelitian ini menggunakan parameter $P=8$, $R=1$, dan metode *uniform* (pola seragam). Histogram LBP ternormalisasi menjadi 10 pita (*bins*) yang digunakan sebagai fitur.

Rumus LBP untuk piksel $(x_c, y_c)$:

$$LBP_{P,R}(x_c, y_c) = \sum_{p=0}^{P-1} s(g_p - g_c) \cdot 2^p$$

di mana $g_c$ adalah nilai piksel pusat, $g_p$ adalah nilai piksel tetangga ke-$p$, dan $s(x) = 1$ jika $x \geq 0$, $s(x) = 0$ jika $x < 0$.

#### 5) Tata Letak Spasial

Citra *grayscale* dibagi menjadi tiga pita horizontal yang sama besar (atas, tengah, bawah). Kepadatan tepi (*edge density*) dihitung pada setiap pita menggunakan deteksi tepi *Canny*. Standar deviasi dari kepadatan ketiga pita juga dihitung sebagai fitur keseragaman spasial.

#### 6) Garis *Hough* dan Kontur Geometris

*Hough Transform* probabilistik [CARI REFERENSI: Hough Transform] diterapkan pada peta tepi untuk mendeteksi segmen garis lurus. Dua fitur diekstraksi: jumlah garis terdeteksi (`hough_line_count`) dan standar deviasi sudut garis-garis tersebut (`hough_line_angle_std`). Kontur dideteksi menggunakan `cv2.findContours()` dengan mode `RETR_EXTERNAL` dan metode `CHAIN_APPROX_SIMPLE`. Dua fitur kontur diekstraksi: jumlah kontur (`contour_count`) dan luas kontur terbesar (`contour_max_area`).

### D. Algoritma *Extra Trees Classifier*

*Extra Trees* (*Extremely Randomized Trees*) [CARI REFERENSI: Geurts 2006] adalah metode *ensemble* berbasis pohon keputusan (*decision tree*) yang merupakan varian dari *Random Forest*. Perbedaan utamanya terletak pada dua aspek:

1. **Pemilihan titik pemisah (*split point*) yang sepenuhnya acak:** Alih-alih mencari titik pemisah terbaik secara lokal, *Extra Trees* memilih titik pemisah secara acak dari rentang nilai fitur. Hal ini mengurangi varians model secara signifikan meskipun sedikit meningkatkan bias.

2. **Penggunaan seluruh data latih:** Tidak seperti *Random Forest* yang menggunakan *bootstrap sampling*, *Extra Trees* menggunakan seluruh data latih untuk melatih setiap pohon, sehingga estimasi varians lebih rendah.

Kriteria pemisahan (*split criterion*) yang digunakan adalah **entropi informasi** (*information entropy*):

$$H(S) = -\sum_{k=1}^{K} p_k \log_2 p_k$$

di mana $p_k$ adalah proporsi sampel kelas $k$ dalam simpul $S$, dan $K$ adalah jumlah kelas.

Penurunan impuritas (*impurity reduction* atau *information gain*) dirumuskan sebagai:

$$\Delta H = H(S) - \frac{|S_L|}{|S|} H(S_L) - \frac{|S_R|}{|S|} H(S_R)$$

di mana $S_L$ dan $S_R$ adalah himpunan bagian setelah pemisahan.

### E. Skema Validasi dan Pencarian *Hyperparameter*

Penelitian ini menggunakan skema ***nested 5-fold stratified cross-validation*** untuk memperoleh estimasi performa yang tidak bias (*unbiased*):

- **Lingkaran luar (*outer loop*):** Data dibagi menjadi 5 *fold* secara stratifikasi (*stratified*), menjaga proporsi kelas pada setiap *fold*. Pada setiap iterasi, 4 *fold* digunakan sebagai data latih dan 1 *fold* sebagai data uji.
- **Lingkaran dalam (*inner loop*):** Pada data latih dari lingkaran luar, dilakukan `GridSearchCV` dengan validasi silang 5-*fold* untuk memilih *hyperparameter* terbaik.

*Hyperparameter* yang dicari beserta ruang pencarian (*search space*)-nya disajikan pada Tabel 3.

**Tabel 3.** Ruang pencarian *hyperparameter*.

| *Hyperparameter* | Nilai yang Dicoba |
|---|---|
| `n_estimators` | {250, 300} |
| `criterion` | {entropy} |
| `max_features` | {0,22; 0,25} |
| `min_samples_split` | {2} |
| `min_samples_leaf` | {1} |

Metrik optimasi yang digunakan dalam `GridSearchCV` adalah **F1-score makro**, yang sesuai untuk permasalahan klasifikasi biner dengan distribusi kelas yang seimbang.

Setelah evaluasi *nested cross-validation*, model dilatih ulang pada keseluruhan data menggunakan *hyperparameter* terbaik yang diperoleh dari `GridSearchCV` akhir. *Hyperparameter* terbaik final adalah `n_estimators=250`, `criterion='entropy'`, `max_features=0,25`, `min_samples_leaf=1`, dan `min_samples_split=2`.

**Tabel 4.** *Hyperparameter* terbaik per *fold*.

| *Fold* | `n_estimators` | `criterion` | `max_features` |
|---|---|---|---|
| 1 | 250 | entropy | 0,22 |
| 2 | 250 | entropy | 0,25 |
| 3 | 300 | entropy | 0,25 |
| 4 | 300 | entropy | 0,22 |
| 5 | 300 | entropy | 0,22 |
| **Final (all data)** | **250** | **entropy** | **0,25** |

### F. Metrik Evaluasi

Metrik evaluasi yang digunakan meliputi:

- **Akurasi (*Accuracy*):** $\frac{TP + TN}{TP + TN + FP + FN}$
- **Presisi (*Precision*) makro:** $\frac{1}{K}\sum_{k=1}^{K} \frac{TP_k}{TP_k + FP_k}$
- **Perulangan (*Recall*) makro:** $\frac{1}{K}\sum_{k=1}^{K} \frac{TP_k}{TP_k + FN_k}$
- **F1-score makro:** $\frac{1}{K}\sum_{k=1}^{K} \frac{2 \cdot P_k \cdot R_k}{P_k + R_k}$
- **ROC-AUC:** Area di bawah kurva *Receiver Operating Characteristic*

Seluruh metrik dihitung secara *out-of-fold* (OOF), yaitu dengan menggabungkan prediksi dari semua *fold* pengujian sehingga setiap sampel diprediksi tepat satu kali.

### G. Diagram Alur Penelitian

```
┌─────────────────────────────────────────────────────────┐
│                   ALUR PENELITIAN                       │
└─────────────────────────────────────────────────────────┘

[Data Mentah]
     │  Citra sepatu (rapi & berantakan)
     ▼
[Deduplikasi SHA-256]
     │  184 citra unik (93 berantakan, 91 rapi)
     ▼
[Pra-pemrosesan]
     │  Resize 256×256 → Grayscale → Normalisasi [0,1]
     ▼
[Ekstraksi Fitur (42 fitur)]
     │  Canny Edge + GLCM + RGB + HSV + LBP + Spasial + Hough/Kontur
     ▼
[Nested 5-Fold Stratified CV]
     ├─ Inner: GridSearchCV (5-fold, F1-macro)
     └─ Outer: Evaluasi OOF
     ▼
[Extra Trees Classifier]
     │  Best params: n_est=250, entropy, max_feat=0.25
     ▼
[Evaluasi Metrik]
     │  Akurasi, Precision, Recall, F1, ROC-AUC
     ▼
[Model Final + Aplikasi Web Streamlit]
```

---

## III. HASIL DAN PEMBAHASAN

### A. Hasil Evaluasi Keseluruhan

Tabel 5 menyajikan hasil evaluasi keseluruhan model *Extra Trees Classifier* menggunakan skema *nested 5-fold stratified cross-validation* pada dataset 184 citra.

**Tabel 5.** Hasil evaluasi model *Extra Trees Classifier* (OOF).

| Metrik | Nilai |
|---|---|
| Akurasi OOF | 80,43% |
| Akurasi rata-rata per *fold* | 80,45% ± 4,26% |
| *Precision* makro | 80,50% |
| *Recall* makro | 80,41% |
| *F1-score* makro | 80,41% |
| *F1-score* makro per *fold* | 80,32% ± 4,42% |
| *ROC-AUC* | 87,67% |

Nilai *ROC-AUC* sebesar **87,67%** menunjukkan bahwa model memiliki kemampuan diskriminasi yang baik antara kedua kelas, bahkan ketika akurasi keseluruhan berada di kisaran 80%. Hal ini mengindikasikan bahwa model mampu memeringkat citra berantakan lebih tinggi daripada citra rapi dengan probabilitas 87,67%.

### B. Analisis per Fold

Gambar 1 menampilkan akurasi pengujian untuk setiap *fold* beserta nilai rata-ratanya.

![Gambar 1. Akurasi per Fold](figures/fold_accuracy.png)

**Tabel 6.** Detail hasil per *fold*.

| *Fold* | Data Latih | Data Uji | Akurasi | *F1-score* Makro |
|---|---|---|---|---|
| 1 | 147 | 37 | 83,78% | 83,68% |
| 2 | 147 | 37 | 72,97% | 72,47% |
| 3 | 147 | 37 | 78,38% | 78,36% |
| 4 | 147 | 37 | 83,78% | 83,77% |
| 5 | 148 | 36 | 83,33% | 83,33% |
| **Rata-rata** | | | **80,45%** | **80,32%** |
| **Std. Deviasi** | | | **4,26%** | **4,42%** |

Variasi akurasi antara *fold* terbesar (83,78%) dan terkecil (72,97%) mencapai **10,81%**. *Fold* 2 menghasilkan akurasi terendah (72,97%), yang kemungkinan disebabkan oleh distribusi sampel yang sulit pada partisi tersebut. Meskipun demikian, selisih antara nilai rata-rata dan nilai *fold* individual masih dalam batas wajar untuk dataset berukuran kecil (184 sampel).

### C. *Confusion Matrix*

Gambar 2 menampilkan *confusion matrix* hasil agregasi prediksi *out-of-fold*.

![Gambar 2. Confusion Matrix OOF](figures/confusion_matrix.png)

**Tabel 7.** *Confusion matrix* model (agregasi OOF).

| | Prediksi: Berantakan | Prediksi: Rapi |
|---|---|---|
| **Aktual: Berantakan** | 77 (TP) | 16 (FN) |
| **Aktual: Rapi** | 20 (FP) | 71 (TN) |

Dari *confusion matrix* pada Tabel 7 dapat disimpulkan:
- Model berhasil mengklasifikasikan **77 dari 93** citra berantakan dengan benar (tingkat kebenaran 82,80%)
- Model berhasil mengklasifikasikan **71 dari 91** citra rapi dengan benar (tingkat kebenaran 78,02%)
- Terdapat **16 citra berantakan** yang salah diklasifikasikan sebagai rapi (*false negative*)
- Terdapat **20 citra rapi** yang salah diklasifikasikan sebagai berantakan (*false positive*)

Jumlah kesalahan yang sedikit lebih besar pada kelas *rapi* (20 kesalahan) dibandingkan kelas *berantakan* (16 kesalahan) menunjukkan bahwa kelas *rapi* lebih sulit diprediksi. Hal ini kemungkinan disebabkan oleh variasi visual yang lebih besar pada citra rak sepatu yang tertata rapi—beberapa kondisi "hampir rapi" atau "rapi tidak sempurna" dapat menyerupai kondisi berantakan dari sudut pandang fitur yang diekstraksi.

**Tabel 8.** Metrik per kelas.

| Kelas | *Precision* | *Recall* | *F1-score* | Jumlah |
|---|---|---|---|---|
| Berantakan | 79,38% | 82,80% | 81,06% | 93 |
| Rapi | 81,61% | 78,02% | 79,77% | 91 |
| **Makro** | **80,50%** | **80,41%** | **80,41%** | **184** |

### D. Analisis Kepentingan Fitur

Gambar 3 menampilkan 10 fitur dengan tingkat kepentingan (*feature importance*) tertinggi berdasarkan model *Extra Trees* yang dilatih pada keseluruhan data.

![Gambar 3. Top 10 Feature Importance](figures/feature_importance.png)

**Tabel 9.** 10 fitur terpenting beserta nilai kepentingannya.

| Peringkat | Fitur | Kepentingan | Kelompok |
|---|---|---|---|
| 1 | `lbp_3` | 0,0462 | LBP |
| 2 | `mean_h` | 0,0461 | HSV |
| 3 | `lbp_7` | 0,0345 | LBP |
| 4 | `lbp_1` | 0,0344 | LBP |
| 5 | `lbp_9` | 0,0305 | LBP |
| 6 | `spatial_band_density_std` | 0,0300 | Spasial |
| 7 | `spatial_band_mid_density` | 0,0300 | Spasial |
| 8 | `skew_g` | 0,0291 | RGB |
| 9 | `lbp_4` | 0,0285 | LBP |
| 10 | `lbp_6` | 0,0281 | LBP |

Dominasi fitur **LBP** (6 dari 10 fitur teratas) mengindikasikan bahwa pola tekstur lokal merupakan diskriminator paling informatif untuk membedakan kondisi rapi dan berantakan. Hal ini masuk akal karena sepatu yang tersusun rapi cenderung menghasilkan pola tekstur yang lebih teratur dan seragam dibandingkan kondisi berantakan.

Fitur `mean_h` (*mean Hue*) di peringkat kedua menunjukkan bahwa warna rata-rata citra juga berperan penting. Variasi warna sepatu yang berbeda-beda dapat membentuk pola distribusi *hue* yang berbeda antara kondisi rapi (sepatu tersusun berdampingan dengan warna terpisah) dan berantakan (tumpukan sepatu dengan warna tercampur).

Fitur **spasial** (`spatial_band_density_std` dan `spatial_band_mid_density`) pada peringkat 6 dan 7 menunjukkan bahwa distribusi tepi pada bagian tengah citra dan keseragaman distribusi spasial juga relevan. Pada rak sepatu yang rapi, tepi-tepi sepatu cenderung terdistribusi lebih merata di seluruh bagian gambar.

### E. Analisis *Overfitting* dan *Underfitting*

Rata-rata akurasi validasi silang dalam (*inner CV F1-score*) berkisar antara 76,24% hingga 80,26%, sementara akurasi pengujian luar (*outer test accuracy*) berkisar antara 72,97% hingga 83,78%. Perbedaan antara performa *inner CV* dan *outer test* tidak konsisten satu arah, mengindikasikan tidak adanya *overfitting* yang signifikan. Model menggeneralisasi dengan baik pada data yang tidak terlihat selama proses optimasi.

Akurasi keseluruhan 80,43% pada dataset 184 sampel menunjukkan kemampuan generalisasi yang wajar. Potensi *underfitting* dapat terjadi mengingat kompleksitas visual yang tinggi dari data citra, namun nilai *ROC-AUC* 87,67% menunjukkan bahwa model masih memiliki daya diskriminasi yang signifikan.

### F. Keterbatasan

Penelitian ini memiliki beberapa keterbatasan:
1. **Ukuran dataset kecil:** 184 citra merupakan jumlah yang relatif terbatas untuk klasifikasi citra secara umum. Penambahan data diharapkan dapat meningkatkan stabilitas dan performa model.
2. **Tidak ada augmentasi data:** Teknik augmentasi citra (*flipping*, *rotation*, *brightness adjustment*) tidak diterapkan, yang dapat membantu memperbesar dataset secara artifisial.
3. **Fitur *handcrafted*:** Meskipun 42 fitur yang dirancang telah memberikan hasil yang memuaskan, pendekatan berbasis *deep learning* seperti *Convolutional Neural Network* (CNN) berpotensi mengekstraksi fitur yang lebih representatif secara otomatis [CARI REFERENSI: CNN image classification].
4. **Variasi kondisi pengambilan gambar:** Dataset dikumpulkan di lingkungan kampus yang spesifik; performa model dapat berbeda pada rak sepatu di lingkungan lain.

---

## IV. KESIMPULAN DAN SARAN

### A. Kesimpulan

Penelitian ini berhasil membangun sistem klasifikasi citra rak sepatu menggunakan pendekatan *computer vision* berbasis ekstraksi fitur dan algoritma *Extra Trees Classifier*. Dari eksperimen yang dilakukan dapat disimpulkan:

1. **Sistem klasifikasi** yang dibangun mampu membedakan kondisi rak sepatu *rapi* dan *berantakan* dengan akurasi *out-of-fold* sebesar **80,43%**, *F1-score* makro **80,41%**, dan *ROC-AUC* **87,67%** menggunakan 184 citra dan 42 fitur.

2. **Fitur LBP** (*Local Binary Pattern*) terbukti menjadi kelompok fitur paling informatif, mendominasi 6 dari 10 fitur teratas berdasarkan skor kepentingan *Extra Trees*. Hal ini mengkonfirmasi bahwa pola tekstur lokal merupakan atribut visual utama yang membedakan kondisi rapi dan berantakan.

3. **Skema *nested 5-fold cross-validation*** dengan `GridSearchCV` memberikan estimasi performa yang lebih andal dibandingkan validasi silang tunggal, menghasilkan *hyperparameter* optimal: `n_estimators=250`, `criterion='entropy'`, dan `max_features=0,25`.

4. **Model** menunjukkan sedikit kesulitan mengklasifikasikan kelas *rapi* (78,02% *recall*) dibandingkan kelas *berantakan* (82,80% *recall*), yang mengindikasikan variasi visual lebih tinggi pada kondisi rapi.

### B. Saran

Beberapa arah pengembangan yang disarankan untuk penelitian lanjutan:

1. **Memperluas dataset:** Penambahan citra dari lingkungan dan kondisi pencahayaan yang berbeda dapat meningkatkan generalisasi model.
2. **Augmentasi data:** Penerapan teknik augmentasi (*rotation*, *flipping*, *brightness jitter*) dapat meningkatkan ukuran dataset secara efektif.
3. **Eksplorasi *deep learning*:** Penggunaan arsitektur *Convolutional Neural Network* (CNN) atau model *transfer learning* (*MobileNet*, *ResNet*) sebagai pembanding dapat mengungkap apakah pendekatan *deep learning* memberikan keuntungan signifikan pada dataset berukuran kecil ini.
4. **Integrasi sistem real-time:** Sistem yang telah dibangun menggunakan *Streamlit* dapat dikembangkan lebih lanjut dengan dukungan kamera *real-time* untuk pemantauan otomatis.
5. **Studi multi-kelas:** Penelitian dapat diperluas untuk mendeteksi tingkat kerapian yang lebih granular (misalnya: sangat rapi, cukup rapi, berantakan, sangat berantakan).

---

## UCAPAN TERIMA KASIH

Penulis mengucapkan terima kasih kepada seluruh pihak yang telah berkontribusi dalam pengumpulan dataset, khususnya rekan-rekan mahasiswa yang telah bersedia mengambil foto rak sepatu di lingkungan kampus untuk keperluan penelitian ini. [PERLU DIISI: Ucapan terima kasih khusus jika ada]

---

## PERNYATAAN KECERDASAN BUATAN

Selama persiapan karya ini, penulis menggunakan [PERLU DIISI: nama alat AI jika digunakan] untuk [PERLU DIISI: keperluan]. Setelah menggunakan alat/layanan tersebut, penulis telah meninjau dan menyunting konten sesuai kebutuhan dan bertanggung jawab penuh atas isi publikasi ini.

---

## KONTRIBUSI PENULIS

[PERLU DIISI: Nama Penulis Pertama]: Konseptualisasi, Kurasi data, Analisis formal, Investigasi, Administrasi proyek, Perangkat lunak, Validasi, Visualisasi, Penulisan – draf asli.

[PERLU DIISI: Nama Penulis Kedua]: Konseptualisasi, Perangkat lunak, Validasi, Penulisan – tinjauan & penyuntingan.

[PERLU DIISI: Nama Penulis Ketiga]: Analisis formal, Investigasi, Sumber daya, Perangkat lunak.

---

## DEKLARASI KONFLIK KEPENTINGAN

Penulis menyatakan tidak memiliki kepentingan finansial atau hubungan pribadi yang diketahui yang dapat mempengaruhi pekerjaan yang dilaporkan dalam makalah ini.

---

## DAFTAR PUSTAKA

[1] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and É. Duchesnay, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[2] P. Geurts, D. Ernst, and L. Wehenkel, "Extremely randomized trees," *Machine Learning*, vol. 63, no. 1, pp. 3–42, 2006. [CARI REFERENSI: verifikasi detail publikasi]

[3] T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 24, no. 7, pp. 971–987, Jul. 2002. [CARI REFERENSI: verifikasi detail publikasi]

[4] R. M. Haralick, K. Shanmugam, and I. Dinstein, "Textural features for image classification," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. SMC-3, no. 6, pp. 610–621, Nov. 1973. [CARI REFERENSI: verifikasi detail publikasi]

[5] J. Canny, "A computational approach to edge detection," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986. [CARI REFERENSI: verifikasi detail publikasi]

[6] D. H. Ballard, "Generalizing the Hough transform to detect arbitrary shapes," *Pattern Recognition*, vol. 13, no. 2, pp. 111–122, 1981. [CARI REFERENSI: verifikasi detail publikasi]

[7] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001. [CARI REFERENSI: verifikasi detail publikasi]

[8] [CARI REFERENSI: paper klasifikasi citra berbasis fitur handcrafted + machine learning klasik]

[9] [CARI REFERENSI: paper image classification survey deep learning vs traditional]

[10] [CARI REFERENSI: paper nested cross-validation untuk evaluasi model yang tidak bias]

[11] [CARI REFERENSI: paper Computer Vision untuk klasifikasi kondisi ruangan/objek]

[12] [CARI REFERENSI: paper GLCM untuk klasifikasi citra]

[13] [CARI REFERENSI: paper LBP untuk klasifikasi citra/tekstur]

[14] [CARI REFERENSI: paper Extra Trees vs Random Forest perbandingan performa]

[15] [CARI REFERENSI: paper GridSearchCV / hyperparameter tuning]

[16] [CARI REFERENSI: paper F1-score sebagai metrik evaluasi klasifikasi tidak seimbang]

[17] [CARI REFERENSI: paper ROC-AUC sebagai metrik evaluasi classifier biner]

[18] [CARI REFERENSI: paper OpenCV untuk pemrosesan citra]

[19] [CARI REFERENSI: paper Streamlit untuk aplikasi machine learning]

[20] [CARI REFERENSI: paper klasifikasi citra berbasis ensemble method]

[21] [CARI REFERENSI: paper kerapian/kebersihan deteksi otomatis dengan vision]

[22] [CARI REFERENSI: paper image preprocessing normalization grayscale effect]

[23] [CARI REFERENSI: paper SHA-256 / data deduplication]

[24] [CARI REFERENSI: paper stratified k-fold cross validation]

[25] [CARI REFERENSI: paper feature importance analysis in ensemble methods]

---

*Catatan: Referensi [2] hingga [25] perlu diverifikasi dan dilengkapi dengan detail publikasi yang akurat. Item bertanda [CARI REFERENSI] perlu dicari sumber primernya sebelum pengiriman ke jurnal.*

---

## LAMPIRAN: DAFTAR ITEM YANG MASIH PERLU DILENGKAPI

### [PERLU DIISI]
| No. | Item | Lokasi dalam Paper |
|---|---|---|
| 1 | Nama penulis pertama, kedua, ketiga | Halaman judul, CRediT |
| 2 | Nama institusi / program studi | Halaman judul |
| 3 | Alamat email korespondensi | Halaman judul |
| 4 | Tanggal diterima / direvisi / diterima | Header |
| 5 | Ucapan terima kasih khusus | Bagian Ucapan Terima Kasih |
| 6 | Nama alat AI yang digunakan (jika ada) | Bagian Deklarasi AI |
| 7 | Kontribusi masing-masing penulis (CRediT) | Bagian Kontribusi Penulis |

### [CARI REFERENSI]
| No. | Topik yang Dibutuhkan |
|---|---|
| [2] | Paper asli Extra Trees: Geurts, Ernst & Wehenkel (2006), Machine Learning journal |
| [3] | Paper asli LBP: Ojala, Pietikäinen & Mäenpää (2002), IEEE TPAMI |
| [4] | Paper asli GLCM: Haralick, Shanmugam & Dinstein (1973), IEEE Trans. SMC |
| [5] | Paper asli Canny Edge: Canny (1986), IEEE TPAMI |
| [6] | Paper Hough Transform: Ballard (1981) atau Duda & Hart (1972) |
| [7] | Paper Random Forest: Breiman (2001), Machine Learning |
| [8] | Paper klasifikasi citra berbasis fitur + ML klasik (penelitian serupa) |
| [9] | Survey klasifikasi citra: deep learning vs traditional approach |
| [10] | Paper nested cross-validation / double cross-validation |
| [11-25] | Lihat daftar [CARI REFERENSI] di Daftar Pustaka |
