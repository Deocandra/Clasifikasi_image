# 09. Kesimpulan & Rekomendasi Ilmiah

## Kesimpulan

Merujuk pada tujuan yang dirumuskan pada **Bab 01**, hasil penelitian proyek klasifikasi kerapihan sepatu dapat disimpulkan sebagai berikut:

1. **Pipeline Ekstraksi Fitur Citra:** Proyek berhasil membangun *pipeline* terstruktur mulai dari deduplikasi berkas mentah menggunakan **SHA-256** (menyaring 388 berkas menjadi **184 citra unik**: `93` Tidak Rapi dan `91` Rapi) hingga ekstraksi **42 fitur citra digital** dari tujuh kelompok (*Canny Edge*, *GLCM*, *RGB*, *HSV*, *LBP*, tata letak spasial, serta garis *Hough* & kontur).
2. **Performa Model Extra Trees Classifier:** Evaluasi ketat menggunakan *Nested 5-Fold Stratified Cross-Validation* dan `GridSearchCV` menghasilkan kinerja yang solid: **Accuracy OOF 80,43%** (`80,45% ± 4,26%` per *fold*), **Precision Makro 80,50%**, **Recall Makro 80,41%**, **F1-Score Makro 80,41%**, dan **ROC-AUC 87,67%**. Fitur tekstur **LBP** dan warna `mean_h` terbukti menjadi kontributor paling dominan.
3. **Kesiapan Deployment:** Model telah dikemas ke dalam aplikasi web **Streamlit** (`app.py`) beserta konfigurasi **Docker** & **Docker Compose** pada port **`8081`** dan dukungan kamera **ESP32-CAM**.

## Keterbatasan Penelitian

- Jumlah sampel unik masih tergolong kecil (**184 citra**), sehingga variasi akurasi antar-*fold* cukup terasa (`72,97%` hingga `83,78%`).
- Belum menerapkan augmentasi citra saat pelatihan pada `train_model.py` maupun perbandingan langsung dengan model *Deep Learning*.
- Kondisi pencahayaan sangat gelap serta latar lantai bermotif ramai masih menjadi penyebab utama kesalahan klasifikasi (*false positive* & *false negative*).

## Rekomendasi Ilmiah & Pengembangan Lanjutan

1. **Perluasan & Keragaman Dataset:** Mengumpulkan lebih banyak citra dari beragam lokasi, jenis alas kaki, latar lantai, serta sudut kamera agar model lebih general.
2. **Pendekatan CNN / Transfer Learning:** Mengeksplorasi arsitektur ringan seperti **MobileNetV3** atau **ResNet** untuk membandingkan ekstraksi fitur otomatis terhadap pendekatan fitur *handcrafted*.
3. **Hyperparameter Tuning Lebih Luas:** Memperluas ruang pencarian parameter menggunakan **GridSearchCV** berskala lebih besar atau **Optuna** (*Bayesian Optimization*).
4. **Explainability (XAI):** Menerapkan **SHAP** untuk penjelasan kontribusi fitur tabular pada tiap prediksi dan **Grad-CAM** apabila beralih ke arsitektur CNN.
5. **Deteksi Objek Sepatu Terlebih Dahulu:** Menambahkan tahap awal *object detection* (misalnya YOLO) untuk melokalisasi area sepatu sebelum menilai kerapihan agar tidak terganggu oleh latar ruangan yang ramai.

## Daftar Pustaka

```{bibliography}
:style: unsrt
```
