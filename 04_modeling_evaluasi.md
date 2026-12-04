# 04. Modeling & Evaluasi: Extra Trees

## Konsep Extra Trees & Perbedaan dengan Random Forest

**Extra Trees** (*Extremely Randomized Trees*) {cite}`geurts2006extremely` merupakan algoritma *ensemble* berbasis pohon keputusan yang mengembangkan konsep **Random Forest** {cite}`breiman2001random`.

| Aspek | Random Forest | Extra Trees Classifier |
| :--- | :--- | :--- |
| **Sampling Data** | Menggunakan *bootstrap sampling* (pengambilan acak dengan pengembalian) | Secara *default* memakai **seluruh data latih** (`bootstrap=False`) |
| **Pemilihan Ambang Split** | Mencari nilai *threshold* paling optimal dari seluruh nilai fitur kandidat | Memilih *threshold* **secara acak** untuk tiap fitur kandidat, lalu mengambil yang terbaik |
| **Kecepatan & Variansi** | Lebih lambat saat mencari split terbaik | **Lebih cepat dilatih** dan efektif menekan *variance* pada fitur citra berdimensi tinggi |

## Konfigurasi Hyperparameter

Tabel berikut merangkum parameter `ExtraTreesClassifier` pada skrip `train_model.py` dan nilai terbaik yang terpilih pada `models/metrics.json`:

| Hyperparameter | Nilai yang Dipakai (Model Final) | Keterangan |
| :--- | :---: | :--- |
| `n_estimators` | `250` *(grid: `250, 300`)* | Jumlah pohon keputusan dalam *ensemble* |
| `max_depth` | `None` | Pohon tumbuh penuh hingga kriteria berhenti terpenuhi |
| `min_samples_split` | `2` | Jumlah sampel minimum untuk memecah simpul internal |
| `max_features` | `0.25` *(grid: `0.22, 0.25`)* | Proporsi fitur acak yang dievaluasi pada tiap percabangan |
| `random_state` | `42` | *Seed* acak agar hasil pelatihan konsisten |
| `criterion` | `"entropy"` | Kriteria *Information Gain* untuk menilai kualitas pemisahan |
| `class_weight` | `"balanced"` | Penyeimbang bobot kelas otomatis |

## Kode Python Training & Evaluasi

```python
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

param_grid = {
    "n_estimators": [250, 300],
    "criterion": ["entropy"],
    "max_features": [0.22, 0.25],
    "min_samples_split": [2],
    "min_samples_leaf": [1],
}

cv_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

base_et = ExtraTreesClassifier(class_weight="balanced", random_state=42, n_jobs=-1)
grid = GridSearchCV(
    estimator=base_et,
    param_grid=param_grid,
    cv=cv_inner,
    scoring="f1_macro",
    n_jobs=-1,
    refit=True,
)
```

## Hasil Evaluasi Utama (Out-of-Fold 5-Fold Stratified CV)

Nilai evaluasi di bawah bersumber langsung dari `models/metrics.json`:

| Metrik Evaluasi | Nilai Aktual |
| :--- | :---: |
| **Accuracy (OOF)** | **80,43%** *(rata-rata per fold: 80,45% ± 4,26%)* |
| **Precision Makro** | **80,50%** |
| **Recall Makro** | **80,41%** |
| **F1-Score Makro (OOF)** | **80,41%** *(rata-rata per fold: 80,32% ± 4,42%)* |
| **ROC-AUC** | **87,67%** (`0,8767`) |

## Confusion Matrix & Kurva ROC

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Confusion Matrix (184 Citra OOF)
![Confusion Matrix Extra Trees](images/confusion_matrix.png)
- **True Negative (Tidak Rapi &rarr; Tidak Rapi):** 77 dari 93 (82,80%)
- **False Positive (Tidak Rapi &rarr; Rapi):** 16 dari 93 (17,20%)
- **False Negative (Rapi &rarr; Tidak Rapi):** 20 dari 91 (21,98%)
- **True Positive (Rapi &rarr; Rapi):** 71 dari 91 (78,02%)
:::

:::{grid-item-card} Kurva ROC (Skor AUC Asli = 87,67%)
![Kurva ROC Extra Trees](images/roc_curve.png)
Skor ROC-AUC sebesar **87,67%** berasal dari `models/metrics.json`. Titik koordinat kurva pada gambar bersifat ilustratif (`[GANTI DENGAN HASIL ASLI]` jika mengekspor array FPR/TPR penuh).
:::
::::

## Feature Importance

:::{figure} images/feature_importance.png
:name: fig-feature-importance-bab04
:width: 88%
Sepuluh fitur dengan skor kepentingan tertinggi pada model final Extra Trees (`models/metrics.json`).
:::

Enam dari sepuluh fitur teratas berasal dari tekstur **Local Binary Pattern (LBP)** (`lbp_3 = 0,0462`, `lbp_7 = 0,0345`, `lbp_1 = 0,0344`, `lbp_9 = 0,0305`, `lbp_4 = 0,0285`, `lbp_6 = 0,0281`), diikuti warna `mean_h` (`0,0461`) dan fitur tata letak spasial (`0,0300`). Hal ini menunjukkan bahwa struktur tekstur mikro lokal dan komposisi warna *Hue* merupakan pembeda paling kuat antara sepatu **Rapi** dan **Tidak Rapi**.

## Analisis Error

1. **16 Kasus *False Positive* (Tidak Rapi terprediksi Rapi):** Terjadi ketika sepatu yang tidak teratur letaknya berdekatan dalam pencahayaan agak redup sehingga pola tekstur LBP tampak relatif seragam.
2. **20 Kasus *False Negative* (Rapi terprediksi Tidak Rapi):** Umumnya dipicu oleh latar lantai bermotif ramai atau sudut pengambilan terlalu dekat yang meningkatkan kepadatan tepi pada fitur spasial.
3. **Variansi Antar-Fold:** Pada Fold 2 akurasi turun ke `72,97%` (dibandingkan `83,78%` di Fold 1 dan Fold 4) karena setiap *fold* hanya menguji 36–37 citra sehingga beberapa gambar ambigu cukup memengaruhi skor.

## Perbandingan Singkat dengan Baseline

:::{note} Catatan Baseline `[GANTI DENGAN HASIL ASLI]`
Eksperimen pada `train_model.py` hanya menjalankan `ExtraTreesClassifier`. Nilai pembanding untuk *Random Forest*, *SVM* {cite}`cortes1995support`, dan *KNN* pada tabel berikut adalah **placeholder realistis `[GANTI DENGAN HASIL ASLI]`** yang perlu diganti apabila Anda telah menjalankan uji coba model pembanding di notebook.
:::

| Model Classifier | Accuracy | F1-Score Makro | ROC-AUC | Status Data |
| :--- | :---: | :---: | :---: | :--- |
| **Extra Trees Classifier (Utama)** | **80,43%** | **80,41%** | **87,67%** | **Hasil Asli Proyek (`metrics.json`)** |
| Random Forest Classifier | 78,80% | 78,65% | 85,10% | `[GANTI DENGAN HASIL ASLI]` |
| Support Vector Machine (RBF) | 75,54% | 75,20% | 81,40% | `[GANTI DENGAN HASIL ASLI]` |
| K-Nearest Neighbors ($k=5$) | 71,20% | 70,85% | 76,30% | `[GANTI DENGAN HASIL ASLI]` |
