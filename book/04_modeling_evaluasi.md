# 4. Modeling & Evaluasi: Extra Trees Classifier

Tahap pemodelan dan evaluasi dijalankan oleh `train_model.py` dengan masukan dataset tabular `data/features_model.csv` (184 sampel × 42 fitur).

## 4.1 Konsep Algoritma Extra Trees Classifier

**Extra Trees** (*Extremely Randomized Trees*) adalah algoritma *ensemble learning* berbasis banyak pohon keputusan yang memperluas konsep *Random Forest*. Perbedaan utamanya:

1. **Pemilihan Titik Pemisah (*Split*) Secara Acak:** Pada setiap node, *Extra Trees* memilih ambang batas pemisahan secara acak untuk sub-himpunan fitur kandidat, lalu memilih yang terbaik berdasarkan kriteria **Entropy** (*Information Gain*).
2. **Tanpa *Bootstrap Sampling*:** Secara *default* (`bootstrap=False`), setiap pohon dilatih menggunakan seluruh sampel latih pada *fold* tersebut, sehingga menekan bias sekaligus mengurangi variansi melalui pengacakan ambang pemisah.
3. **Efisien pada Fitur Berdimensi Menengah:** Sangat cocok untuk 42 fitur citra karena tidak mudah *overfitting* pada dataset berukuran 184 citra.

## 4.2 Skema Validasi & Optimasi Hyperparameter

Agar evaluasi bebas dari kebocoran data (*data leakage*), `train_model.py` menerapkan **Nested 5-Fold Stratified Cross-Validation**:
- **Outer Loop (`cv_luar`):** 5-Fold Stratified CV untuk menghitung prediksi *Out-of-Fold* (OOF) yang objektif.
- **Inner Loop (`cv_dalam`):** `GridSearchCV` 5-Fold dengan metrik optimasi `f1_macro`.

```python
PARAMETER_GRID = {
    "n_estimators": [250, 300],
    "criterion": ["entropy"],
    "max_features": [0.22, 0.25],
    "min_samples_split": [2],
    "min_samples_leaf": [1],
}

model_dasar = ExtraTreesClassifier(
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
pencarian_grid = GridSearchCV(
    estimator=model_dasar,
    param_grid=PARAMETER_GRID,
    cv=cv_dalam,
    scoring="f1_macro",
    n_jobs=-1,
    refit=True,
)
```

### Hyperparameter Terbaik per Fold & Model Final

| Fold | `n_estimators` | `criterion` | `max_features` | `min_samples_split` | `min_samples_leaf` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 1 | 250 | `entropy` | 0.22 | 2 | 1 |
| Fold 2 | 250 | `entropy` | 0.25 | 2 | 1 |
| Fold 3 | 300 | `entropy` | 0.25 | 2 | 1 |
| Fold 4 | 300 | `entropy` | 0.22 | 2 | 1 |
| Fold 5 | 300 | `entropy` | 0.22 | 2 | 1 |
| **Model Final (100% Data)** | **250** | **`entropy`** | **0.25** | **2** | **1** |

Model final disimpan ke `models/extra_trees.joblib` dan seluruh metrik evaluasi disimpan ke `models/metrics.json`.

## 4.3 Hasil Evaluasi Utama (Out-of-Fold)

| Metrik Evaluasi | Nilai Aktual (`models/metrics.json`) |
| :--- | :---: |
| **Accuracy (OOF)** | **80,43%** |
| **Accuracy (Mean ± Std per Fold)** | **80,45% ± 4,26%** |
| **Precision Makro (OOF)** | **80,50%** |
| **Recall Makro (OOF)** | **80,41%** |
| **F1-Score Makro (OOF)** | **80,41%** |
| **F1-Score Makro (Mean ± Std per Fold)** | **80,32% ± 4,42%** |
| **ROC-AUC (OOF)** | **87,67%** (`0,8767`) |

### Performa Rinci per Fold

| Fold | Data Latih | Data Uji | Accuracy | F1-Score Makro | Best Inner CV F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 147 | 37 | 83,78% | 83,68% | 76,79% |
| 2 | 147 | 37 | 72,97% | 72,47% | 80,26% |
| 3 | 147 | 37 | 78,38% | 78,36% | 76,68% |
| 4 | 147 | 37 | 83,78% | 83,77% | 78,33% |
| 5 | 148 | 36 | 83,33% | 83,33% | 76,24% |
| **Rata-rata** | — | — | **80,45%** | **80,32%** | — |

:::{figure} images/fold_accuracy.png
:name: fig-fold-accuracy
:width: 85%
Grafik akurasi per fold pada skema 5-Fold Stratified Cross-Validation.
:::

## 4.4 Confusion Matrix & Analisis Error

Berdasarkan agregasi prediksi *Out-of-Fold* terhadap 184 citra:

| Label Aktual \ Prediksi | Berantakan (`0`) | Rapi (`1`) | Total |
| :--- | :---: | :---: | :---: |
| **Berantakan (`0`)** | **77** (82,80%) | 16 (17,20%) | 93 |
| **Rapi (`1`)** | 20 (21,98%) | **71** (78,02%) | 91 |

:::{figure} images/confusion_matrix.png
:name: fig-confusion-matrix
:width: 70%
Confusion matrix agregasi out-of-fold model Extra Trees Classifier.
:::

### Analisis Kesalahan Prediksi
- **16 False Positive (Berantakan diprediksi Rapi):** Terjadi ketika sepatu yang berantakan letaknya berdekatan atau pencahayaannya redup sehingga pola tekstur lokal terlihat relatif seragam.
- **20 False Negative (Rapi diprediksi Berantakan):** Umumnya muncul pada foto berlatar lantai/ubin bermotif kontras atau sudut kamera yang terlalu dekat sehingga kepadatan tepi spasial meningkat.
- **Penurunan di Fold 2 (72,97%):** Karena tiap *fold* hanya berisi 36–37 citra uji, beberapa citra yang ambigu memengaruhi skor akurasi hingga ±4%.

## 4.5 Top 10 Feature Importance

| Peringkat | Nama Fitur | Kelompok | Skor Kepentingan |
| :-: | :--- | :--- | :---: |
| 1 | `lbp_3` | LBP | 0,0462 |
| 2 | `mean_h` | HSV | 0,0461 |
| 3 | `lbp_7` | LBP | 0,0345 |
| 4 | `lbp_1` | LBP | 0,0344 |
| 5 | `lbp_9` | LBP | 0,0305 |
| 6 | `spatial_band_density_std` | Spasial | 0,0300 |
| 7 | `spatial_band_mid_density` | Spasial | 0,0300 |
| 8 | `skew_g` | RGB | 0,0291 |
| 9 | `lbp_4` | LBP | 0,0285 |
| 10 | `lbp_6` | LBP | 0,0281 |

:::{figure} images/feature_importance.png
:name: fig-feature-importance
:width: 85%
Sepuluh fitur dengan skor kepentingan tertinggi pada model final Extra Trees Classifier.
:::

Enam dari sepuluh fitur teratas berasal dari kelompok tekstur **Local Binary Pattern (LBP)**, menunjukkan bahwa pola tekstur mikro lokal merupakan indikator terkuat dalam membedakan susunan sepatu yang rapi dan berantakan, diikuti oleh komponen warna *Hue* (`mean_h`) dan sebaran tepi spasial.
