# Klasifikasi Kerapian Citra Sepatu

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan kondisi kerapian penataan sepatu (**Rapi** vs **Berantakan**) menggunakan **Extra Trees Classifier** dan ekstraksi 42 fitur citra digital (Canny Edge, GLCM, Statistik Warna RGB/HSV, LBP Histogram, Tata Letak Spasial, dan Geometri Hough/Kontur).

## Struktur File Utama (Root)
- `Dockerfile` — Konfigurasi build Docker image dan perintah menjalankan aplikasi pada port `8081`
- `docker-compose.yml` — Orkestrasi untuk menjalankan container aplikasi pada port `8081`
- `requirements.txt` — Daftar dependensi Python
- `app.py` — Aplikasi web Streamlit
- `src/image_features.py` — Modul ekstraksi 42 fitur citra digital
- `models/extra_trees.joblib` & `models/metrics.json` — Model terlatih dan metadata evaluasi
- `prepare_dataset.py` & `train_model.py` — Skrip ekstraksi fitur dan pelatihan ulang model

## Cara Menjalankan dengan Docker Compose (Direkomendasikan)

Pastikan **Docker** dan **Docker Compose** sudah terpasang dan berjalan, lalu jalankan perintah berikut di root project:

```bash
docker-compose up -d --build
```
atau jika menggunakan Docker Compose plugin v2:
```bash
docker compose up -d --build
```

Setelah container berjalan, buka browser dan akses:
```
http://localhost:8081
```

Untuk menghentikan container:
```bash
docker-compose down
```

## Cara Build & Run Manual dengan Dockerfile

```bash
docker build -t klasifikasi-citra-sepatu:latest .
docker run -d -p 8081:8081 --name klasifikasi-citra-sepatu klasifikasi-citra-sepatu:latest
```

## Cara Menjalankan Tanpa Docker (Lokal)

```bash
pip install -r requirements.txt
streamlit run app.py --server.port=8081
```

## Koneksi Modul Kamera ESP32-CAM (`ShoeSense-CAM`)

*(Jangan mengubah atau mem-flash ulang kode di ESP32-CAM.)*

1. Nyalakan modul **ESP32-CAM** via kabel Micro-USB (tunggu ±5 detik hingga Hotspot WiFi aktif).
2. Hubungkan WiFi laptop ke jaringan atau hotspot **ESP32-CAM**, lalu jalankan aplikasi secara lokal:
   ```powershell
   streamlit run app.py --server.port=8081
   ```
3. Pada tab **Live View & Auto Capture** (atau tab **Prediksi**), masukkan alamat IP/URL ESP32-CAM pada kolom pengaturan (atau klik **Cari Otomatis** melalui UDP port `4210`).
4. Gunakan kamera **Camo** (otomatis dipilih sebagai default bila terdeteksi) bersamaan dengan **ESP32-CAM**, atur interval pengambilan gambar otomatis (kelipatan 5 atau input manual minimal 1 detik), lalu tekan **Mulai** / **Berhenti** / **Ambil Gambar**. Hasil tersimpan di `captures/camo/` dan `captures/esp32/`.

