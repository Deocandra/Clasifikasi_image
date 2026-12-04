# 5. Deployment Aplikasi Web Dashboard Sesuai Project

Model `ExtraTreesClassifier` terlatih (`models/extra_trees.joblib`) di-deploy sebagai aplikasi web interaktif **Streamlit** yang dibungkus dalam **Docker** dan **Docker Compose** pada port **`8081`**.

## 5.1 Arsitektur Aplikasi Web & Container

```text
[Upload / Webcam / ESP32-CAM (/capture)]
                   │
                   ▼
     [Docker Container (:8081)]
     ├── app.py              (UI Dashboard 4 Tab + Riwayat CSV)
     ├── ui_components.py    (Kartu Hasil, Gauge & Grafik Plotly)
     ├── style.css           (Tema Modern Adaptif Light/Dark)
     ├── src/image_features.py (Ekstraksi 42 Fitur Citra)
     └── models/extra_trees.joblib + metrics.json
                   │
                   ▼
   [Hasil: Rapi / Tidak Rapi + Confidence Score]
```

### Fitur Utama Dashboard (`app.py`)
1. **3 Sumber Masukan Gambar:**
   - **Upload Gambar:** Mendukung *drag & drop* file `.jpg`, `.jpeg`, `.png`.
   - **Ambil Foto via Webcam:** Menggunakan `st.camera_input` langsung dari browser.
   - **Kamera ESP32-CAM (WiFi/IP):** Mengambil gambar langsung dari endpoint HTTP *snapshot* (`http://<IP_ESP32>/capture`) maupun *stream* MJPEG.
2. **4 Tab Terstruktur:** *Prediksi*, *Performa Model* (Heatmap Confusion Matrix, ROC Curve, Feature Importance, Metrik per Fold), *Tentang Dataset*, dan *Panduan*.
3. **Diagnostik & Riwayat:** Visualisasi 3 panel (RGB, *Grayscale*, *Canny Edge*), rincian 42 nilai fitur, serta tabel riwayat prediksi sesi lengkap dengan tombol **Unduh Riwayat CSV**.

## 5.2 Konfigurasi Docker & Docker Compose (Port 8081)

Aplikasi diorkestrasi menggunakan dua file utama di root repositori:

### `Dockerfile`
```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /root/.streamlit && \
    printf '[general]\nemail = ""\n' > /root/.streamlit/credentials.toml

EXPOSE 8081

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:8081/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8081", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
```

### `docker-compose.yml`
```yaml
services:
  klasifikasi-sepatu:
    build:
      context: .
      dockerfile: Dockerfile
    image: klasifikasi-citra-sepatu:latest
    container_name: klasifikasi-citra-sepatu
    ports:
      - "8081:8081"
    restart: unless-stopped
```

## 5.3 Cara Menjalankan Aplikasi

### Menggunakan Docker Compose (Direkomendasikan)
```powershell
docker-compose up -d --build
```
Setelah container berjalan, buka browser dan akses: **`http://localhost:8081`**.

Untuk menghentikan container:
```powershell
docker-compose down
```

### Menjalankan Secara Lokal Tanpa Docker
```powershell
pip install -r requirements.txt
streamlit run app.py --server.port=8081
```

## 5.4 Integrasi Modul Kamera ESP32-CAM

:::{tip} Langkah Koneksi ESP32-CAM ke Dashboard Docker
1. *Flash* **ESP32-CAM** dengan firmware HTTP camera server (misalnya contoh `CameraWebServer` di Arduino IDE) dan catat alamat IP-nya dari Serial Monitor (contoh: `192.168.1.50`).
2. Pastikan **ESP32-CAM** dan perangkat yang menjalankan Docker terhubung pada **jaringan WiFi/LAN yang sama**.
3. Di dashboard web (`http://localhost:8081`), pilih metode input **`Kamera ESP32-CAM (WiFi/IP)`**.
4. Masukkan IP (misalnya `192.168.1.50`, otomatis diarahkan ke `/capture`), klik **Ambil Foto ESP32**, lalu tekan **Prediksi Kerapihan Sepatu**.
:::
