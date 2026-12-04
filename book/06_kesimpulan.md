# 6. Kesimpulan & Rekomendasi Ilmiah

## 6.1 Kesimpulan

Berdasarkan seluruh tahapan pengembangan dan eksperimen yang telah dilakukan, dapat disimpulkan bahwa:

1. **Pipeline Ekstraksi Fitur Citra:** Proses pembersihan duplikasi **SHA-256** berhasil menyaring 388 berkas mentah menjadi **184 citra unik** (`93` Berantakan dan `91` Rapi), yang kemudian diubah menjadi **42 fitur citra digital** dari tujuh kelompok (*Canny Edge*, *GLCM*, *RGB*, *HSV*, *LBP*, tata letak spasial, serta garis *Hough* & kontur).
2. **Performa Model Extra Trees Classifier:** Evaluasi menggunakan *Nested 5-Fold Stratified Cross-Validation* dan `GridSearchCV` menghasilkan kinerja yang stabil dengan **akurasi OOF sebesar 80,43%** (`80,45% ± 4,26%` per fold), **precision makro 80,50%**, **recall makro 80,41%**, **F1-score makro 80,41%**, dan **ROC-AUC sebesar 87,67%**.
3. **Fitur Paling Berpengaruh:** Tekstur lokal **Local Binary Pattern (LBP)** mendominasi 6 dari 10 peringkat fitur terpenting (dengan `lbp_3` sebesar `0,0462`), diikuti fitur warna `mean_h` (`0,0461`) dan kerapatan tepi spasial.
4. **Deployment Siap Pakai:** Model telah diintegrasikan ke dalam dashboard **Streamlit** (`app.py`) dan dikemas menggunakan **Docker** & **Docker Compose** pada port **`8081`**, lengkap dengan fitur unggah gambar, webcam, koneksi **ESP32-CAM**, serta unduh riwayat CSV.

## 6.2 Keterbatasan Penelitian

- Jumlah citra unik masih terbatas (**184 citra**) sehingga variasi skor antar *fold* masih terlihat (akurasi terendah 72,97% pada Fold 2 dan tertinggi 83,78% pada Fold 1 & Fold 4).
- Belum diterapkan teknik augmentasi data citra selama pelatihan.
- Belum dilakukan perbandingan langsung terhadap model berbasis *Deep Learning* (CNN) pada dataset yang sama.

## 6.3 Rekomendasi Pengembangan Lanjutan

1. **Perluasan & Augmentasi Dataset:** Menambah jumlah foto dari berbagai jenis rak, sudut pandang, serta kondisi pencahayaan, disertai augmentasi rotasi ringan dan kecerahan untuk meningkatkan generalisasi model.
2. **Eksplorasi *Deep Learning* & *Transfer Learning*:** Membandingkan performa *Extra Trees* dengan arsitektur CNN ringan (seperti *MobileNetV3* atau *EfficientNet-Lite*) serta menambahkan metode *explainability* seperti **SHAP** atau **Grad-CAM**.
3. **Otomasi Pemantauan ESP32-CAM:** Mengembangkan layanan *polling* berkala ke endpoint `/capture` pada **ESP32-CAM** disertai sistem notifikasi otomatis apabila kondisi rak sepatu terdeteksi berantakan dalam durasi tertentu.

## 6.4 Daftar Pustaka

1. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
2. P. Geurts, D. Ernst, and L. Wehenkel, "Extremely randomized trees," *Machine Learning*, vol. 63, no. 1, pp. 3–42, 2006.
3. T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 24, no. 7, pp. 971–987, Jul. 2002.
4. R. M. Haralick, K. Shanmugam, and I. Dinstein, "Textural features for image classification," *IEEE Trans. Syst. Man Cybern.*, vol. SMC-3, no. 6, pp. 610–621, Nov. 1973.
5. J. Canny, "A computational approach to edge detection," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986.
6. D. H. Ballard, "Generalizing the Hough transform to detect arbitrary shapes," *Pattern Recognition*, vol. 13, no. 2, pp. 111–122, 1981.
