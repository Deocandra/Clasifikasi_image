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

## Koneksi Modul Kamera ESP32-CAM

1. Flash **ESP32-CAM** dengan firmware HTTP camera server (misalnya contoh bawaan Arduino IDE `CameraWebServer`) dan catat alamat IP lokalnya (misalnya `192.168.1.50`).
2. Pastikan **ESP32-CAM** dan perangkat yang menjalankan Docker berada di jaringan WiFi/LAN yang sama.
3. Pada sidebar aplikasi web (`http://localhost:8081`), pilih sumber gambar **Kamera ESP32-CAM (WiFi/IP)**.
4. Masukkan IP atau URL snapshot (contoh `http://192.168.1.50/capture` atau cukup `192.168.1.50`), klik **Ambil Foto ESP32**, lalu klik **Klasifikasikan Gambar Ini**.

