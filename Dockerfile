# Gunakan image resmi Python 3.12 slim agar ukuran container ringan
FROM python:3.12-slim

# Hindari pembuatan file .pyc dan aktifkan unbuffered output untuk log
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install library sistem minimal (curl untuk healthcheck, libglib2.0-0 untuk OpenCV/PIL)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install dependensi Python terlebih dahulu agar memanfaatkan Docker layer cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin source code aplikasi dan model terlatih
COPY . .

# Hindari prompt email interaktif Streamlit saat container pertama kali berjalan
RUN mkdir -p /root/.streamlit && \
    printf '[general]\nemail = ""\n' > /root/.streamlit/credentials.toml

# Buka hanya 1 port aplikasi sesuai ketentuan (8081)
EXPOSE 8081

# Pemeriksaan kesehatan container Streamlit
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:8081/_stcore/health || exit 1

# Jalankan aplikasi Streamlit pada port 8081
CMD ["streamlit", "run", "app.py", "--server.port=8081", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
