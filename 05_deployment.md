# 05. Deployment: Aplikasi Web Dashboard

Jupyter Book berfungsi sebagai laporan dokumentasi statis, sedangkan inferensi model secara *real-time* dijalankan melalui aplikasi web **Streamlit** (`app.py`) yang dikemas ke dalam **Docker** (`Dockerfile` dan `docker-compose.yml`) pada port **`8081`**.

## Arsitektur Deployment

:::{figure} images/deployment_architecture.png
:name: fig-deployment-arch
:width: 95%
Alur arsitektur deployment dari masukan gambar (Upload, Webcam, atau ESP32-CAM) menuju kontainer Docker Streamlit port 8081 dan model Extra Trees.
:::

Alur eksekusi sistem:
1. **Lapisan Masukan (*Client / Edge*):** Pengguna mengunggah foto melalui browser, mengambil gambar via webcam, atau terhubung ke modul **ESP32-CAM (`ShoeSense-CAM`)** via endpoint `http://192.168.4.1/capture` (mendukung *discovery* UDP port `4210`, pengecekan `/status`, serta kontrol indikator `/led?state=on|off`).
2. **Lapisan Aplikasi Web (`app.py` & `ui_components.py`):** Streamlit berjalan di dalam kontainer Docker pada port `8081`, memuat model sekali menggunakan `@st.cache_resource`.
3. **Lapisan Inferensi (`src/image_features.py` + `models/extra_trees.joblib`):** Citra diekstraksi menjadi 42 fitur lalu diprediksi oleh *Extra Trees Classifier*.
4. **Lapisan Output & Umpan Balik ESP32:** Menampilkan label (**Rapi** / **Tidak Rapi**), *confidence gauge*, grafik probabilitas, diagnostik 3 panel, tabel riwayat CSV, serta menyalakan LED ESP32 apabila terdeteksi **Tidak Rapi**.

## Tangkapan Layar & Tautan Aplikasi Streamlit

:::{figure} images/streamlit_dashboard_placeholder.png
:name: fig-streamlit-placeholder
:width: 92%
Ilustrasi tata letak dashboard Streamlit. `[GANTI DENGAN TANGKAPAN LAYAR ASLI]` setelah menjalankan aplikasi pada browser.
:::

- **Tautan Aplikasi Online:** `[GANTI DENGAN URL ASLI]` *(contoh: `https://nama-app-anda.streamlit.app` atau `https://huggingface.co/spaces/username/klasifikasi-sepatu`)*
- **Akses Lokal / Docker:** `http://localhost:8081`

## Cara Menjalankan di Lokal & Docker

### 1. Menjalankan Langsung dengan Python (Lokal)
```bash
pip install -r requirements.txt
streamlit run app.py
```
*(Atau tambahkan `--server.port=8081` jika ingin menggunakan port `8081`.)*

### 2. Menjalankan dengan Docker Compose (Port `8081`)
```bash
docker-compose up -d --build
```
Setelah selesai, buka `http://localhost:8081` di browser.

## Opsi Hosting Aplikasi Produksi

| Platform Hosting | Kelebihan | Kesesuaian dengan Proyek Ini |
| :--- | :--- | :--- |
| **Streamlit Community Cloud** | Gratis untuk repo GitHub publik, langsung membaca `app.py` dan `requirements.txt`. | Sangat cocok untuk demo cepat tanpa perlu mengelola server Docker sendiri. |
| **Hugging Face Spaces** | Mendukung **Docker SDK** maupun Streamlit secara langsung dengan *resource* gratis. | Sangat ideal karena `Dockerfile` proyek di port `8081` dapat langsung dipakai. |
| **Render / Railway / VPS** | Mendukung `Dockerfile` kustom, domain sendiri, dan integrasi API terpisah. | Cocok untuk deployment produksi jangka panjang atau integrasi jaringan kamera lokal. |
