"""
app.py
Dashboard Streamlit untuk klasifikasi kerapihan sepatu (Rapi vs Tidak Rapi).
Model: Extra Trees Classifier (models/extra_trees.joblib)

Penggunaan:
    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import io
import json
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

from src.image_features import (  # noqa: E402
    extract_feature_vector,
    generate_diagnostic_views,
    get_feature_names,
)
from ui_components import (  # noqa: E402
    create_confidence_gauge,
    create_confusion_matrix_heatmap,
    create_dataset_donut_chart,
    create_feature_importance_chart,
    create_fold_performance_chart,
    create_probability_bar,
    create_roc_curve_chart,
    load_css,
    render_empty_state,
    render_footer,
    render_guide_cards,
    render_hero_header,
    render_prediction_card,
    render_sample_gallery,
    render_sidebar_about,
    render_sidebar_brand,
)


# ===========================================================================
# KONFIGURASI & KONSTANTA TERPUSAT (MUDAH DISESUAIKAN)
# ===========================================================================

MODEL_PATH: Path = ROOT / "models" / "extra_trees.joblib"
METRICS_PATH: Path = ROOT / "models" / "metrics.json"
STYLE_PATH: Path = ROOT / "style.css"
GALLERY_DIR: Path = ROOT / "assets" / "images"

APP_CONFIG: dict[str, Any] = {
    "page_title": "Klasifikasi Kerapihan Sepatu",
    "page_icon": "👟",
    "hero_title": "Dashboard Klasifikasi Kerapihan Sepatu",
    "hero_subtitle": (
        "Sistem deteksi otomatis kondisi susunan sepatu (Rapi vs Tidak Rapi) "
        "berbasis Computer Vision dan algoritma Extra Trees Classifier."
    ),
    "badges": [
        "Extra Trees Classifier",
        "Image Classification",
        "42 Fitur Citra",
        "5-Fold Stratified CV",
    ],
    "sidebar_title": "ShoeTidiness AI",
    "sidebar_subtitle": "Extra Trees Image Classifier",
    "about_text": (
        "Aplikasi ini mengklasifikasikan citra penataan sepatu ke dalam kelas "
        "<strong>Rapi</strong> dan <strong>Tidak Rapi</strong> menggunakan 42 fitur "
        "tepi, tekstur GLCM, warna RGB/HSV, LBP, tata letak spasial, serta geometri kontur."
    ),
    "footer_text": (
        "<strong>Dashboard Klasifikasi Kerapihan Sepatu</strong> • "
        "Extra Trees Classifier + GridSearchCV • "
        "Python · Scikit-Learn · OpenCV · Scikit-Image · Plotly · Streamlit"
    ),
    # Palet warna tema (Biru / Teal + Aksen)
    "palette": {
        "primary": "#0D9488",
        "secondary": "#0284C7",
        "accent": "#F59E0B",
        "success": "#10B981",
        "danger": "#EF4444",
    },
    # Pemetaan label internal model -> label tampilan UI
    "label_display_map": {
        "rapi": "Rapi",
        "berantakan": "Tidak Rapi",
    },
    # Informasi dataset sesuai prepare_dataset.py & metrics.json
    "dataset_info": {
        "total_images": 184,
        "class_counts": {"Rapi": 91, "Tidak Rapi": 93},
        "resolution": "256 × 256 px",
        "dedup_method": "SHA-256",
        "n_features": 42,
        "cv_scheme": "Nested 5-Fold Stratified CV",
    },
    # Fallback metrik bila models/metrics.json belum tersedia
    # (Jika metrics.json ada, angka asli dari JSON akan digunakan otomatis)
    "fallback_metrics": {
        "accuracy": 0.8043,         # [GANTI DENGAN HASIL ASLI jika melatih ulang]
        "precision_macro": 0.8050,  # [GANTI DENGAN HASIL ASLI jika melatih ulang]
        "recall_macro": 0.8041,     # [GANTI DENGAN HASIL ASLI jika melatih ulang]
        "f1_macro": 0.8041,         # [GANTI DENGAN HASIL ASLI jika melatih ulang]
        "roc_auc": 0.8767,          # [GANTI DENGAN HASIL ASLI jika melatih ulang]
        "confusion_matrix": [[77, 16], [20, 71]],
    },
    # Data kurva ROC (metrics.json hanya menyimpan skalar roc_auc, belum menyimpan array FPR/TPR)
    "roc_curve_placeholder": {
        "note": "[GANTI DENGAN HASIL ASLI] Koordinat kurva ROC merupakan ilustrasi realistis yang diselaraskan dengan skor ROC-AUC asli.",
        "fpr": [0.00, 0.03, 0.08, 0.14, 0.17, 0.24, 0.35, 0.50, 0.72, 1.00],
        "tpr": [0.00, 0.38, 0.58, 0.72, 0.78, 0.85, 0.91, 0.95, 0.98, 1.00],
    },
}


# ===========================================================================
# KONFIGURASI HALAMAN & INJEKSI CSS
# ===========================================================================

st.set_page_config(
    page_title=APP_CONFIG["page_title"],
    page_icon=APP_CONFIG["page_icon"],
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css(STYLE_PATH)


# ===========================================================================
# PEMUATAN MODEL & METADATA (TIDAK MENGUBAH LOGIKA ASLI)
# ===========================================================================

@st.cache_resource(show_spinner="Memuat model Extra Trees Classifier…")
def load_model_and_metrics() -> tuple | None:
    """Memuat file model Extra Trees (.joblib) dan metadata evaluasi (.json).

    Mengembalikan:
        Tuple (model, dict_metrik) atau None jika file belum tersedia.
    """
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        return None
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


loaded = load_model_and_metrics()


# ===========================================================================
# FUNGSI UTILITAS GAMBAR, ESP32-CAM, & INFERENSI (LOGIKA MODEL TETAP SAMA)
# ===========================================================================

def pil_to_rgb(pil_img: Image.Image) -> np.ndarray:
    """Mengonversi objek PIL Image ke array numpy RGB berformat uint8."""
    return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)


def format_display_label(raw_label: str) -> str:
    """Memetakan label kelas internal model ke label tampilan yang ramah pengguna."""
    return APP_CONFIG["label_display_map"].get(raw_label.lower(), raw_label.capitalize())


def normalize_esp32_base_url(raw_url: str) -> str:
    """Menormalisasi alamat IP/URL ESP32-CAM menjadi base URL tanpa path endpoint."""
    cleaned = raw_url.strip()
    if not cleaned:
        cleaned = "http://192.168.4.1"
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Format URL tidak valid. Contoh: http://192.168.4.1")
    path = parsed.path.rstrip("/")
    for suffix in ("/capture", "/status", "/led", "/stream"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def normalize_esp32_url(raw_url: str) -> str:
    """Menormalisasi alamat IP/URL ESP32-CAM ke endpoint snapshot HTTP (/capture)."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Alamat IP atau URL ESP32-CAM tidak boleh kosong.")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Format URL tidak valid. Contoh: http://192.168.4.1")
    path = parsed.path if parsed.path not in ("", "/") else "/capture"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


def check_esp32_status(raw_url: str, timeout: float = 2.0) -> dict[str, Any] | None:
    """Mengambil JSON status kamera dari endpoint GET {ESP32_URL}/status."""
    try:
        base_url = normalize_esp32_base_url(raw_url)
        req = urllib.request.Request(
            f"{base_url}/status",
            headers={"User-Agent": "Streamlit-ShoeSense-Client/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read(65536).decode("utf-8", errors="ignore")
            data = json.loads(payload)
            if isinstance(data, dict):
                data.setdefault("base_url", base_url)
                return data
    except Exception:
        return None
    return None


def discover_esp32_cam(udp_port: int = 4210, timeout: float = 1.5) -> tuple[str | None, dict[str, Any] | None]:
    """Mencari ESP32-CAM otomatis via UDP Broadcast port 4210 ('SHOESENSE_DISCOVER')
    lalu fallback cek http://192.168.4.1 dan http://shoesense-cam.local.
    """
    # 1. UDP Broadcast discovery (port 4210)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(timeout)
            sock.sendto(b"SHOESENSE_DISCOVER", ("255.255.255.255", udp_port))
            raw_reply, addr = sock.recvfrom(4096)
            text_reply = raw_reply.decode("utf-8", errors="ignore").strip()
            info: dict[str, Any] = {}
            try:
                parsed_json = json.loads(text_reply)
                if isinstance(parsed_json, dict):
                    info = parsed_json
            except json.JSONDecodeError:
                pass
            found_ip = str(info.get("ip") or addr[0]).strip()
            if found_ip:
                base_url = normalize_esp32_base_url(found_ip)
                status_data = check_esp32_status(base_url, timeout=1.5) or info
                return base_url, status_data
    except OSError:
        pass

    # 2. Fallback cek alamat AP default & hostname mDNS
    for candidate in ("http://192.168.4.1", "http://shoesense-cam.local"):
        status_data = check_esp32_status(candidate, timeout=1.5)
        if status_data is not None:
            return candidate, status_data

    return None, None


def set_esp32_led(raw_url: str, state_on: bool, timeout: float = 2.0) -> tuple[bool, str]:
    """Mengontrol LED indikator merah ESP32-CAM via GET {ESP32_URL}/led?state=on|off."""
    state_str = "on" if state_on else "off"
    try:
        base_url = normalize_esp32_base_url(raw_url)
        led_url = f"{base_url}/led?state={state_str}"
        req = urllib.request.Request(led_url, headers={"User-Agent": "Streamlit-ShoeSense-Client/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read(1024)
        return True, f"LED ESP32 diatur ke `{state_str.upper()}` (`{led_url}`)"
    except Exception as exc:
        return False, f"Gagal mengirim sinyal LED `{state_str}` ke ESP32: {exc}"


def _extract_jpeg_from_mjpeg_stream(resp, max_bytes: int = 2 * 1024 * 1024) -> bytes:
    """Mengambil satu frame JPEG pertama dari stream MJPEG ESP32-CAM."""
    buf = bytearray()
    while len(buf) < max_bytes:
        chunk = resp.read(4096)
        if not chunk:
            break
        buf.extend(chunk)
        start = buf.find(b"\xff\xd8")
        if start != -1:
            end = buf.find(b"\xff\xd9", start + 2)
            if end != -1:
                return bytes(buf[start : end + 2])
    raise ValueError("Frame JPEG tidak ditemukan dari stream ESP32-CAM.")


def fetch_esp32_image(raw_url: str, timeout: float = 8.0) -> tuple[Image.Image, str]:
    """Mengambil satu frame gambar dari ESP32-CAM melalui HTTP snapshot atau MJPEG stream."""
    target_url = normalize_esp32_url(raw_url)
    req = urllib.request.Request(target_url, headers={"User-Agent": "Streamlit-ESP32-Client/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "multipart/x-mixed-replace" in content_type:
            img_bytes = _extract_jpeg_from_mjpeg_stream(resp)
        else:
            img_bytes = resp.read(10 * 1024 * 1024)

    pil_img = Image.open(io.BytesIO(img_bytes))
    pil_img.load()
    return pil_img, target_url


def compute_image_signature(image_rgb: np.ndarray, source_name: str) -> str:
    """Membuat sidik jari singkat untuk mengenali apakah gambar input berubah."""
    h = hashlib.sha256()
    h.update(source_name.encode("utf-8", errors="ignore"))
    h.update(str(image_rgb.shape).encode("utf-8"))
    h.update(image_rgb.tobytes()[:4096])
    return h.hexdigest()[:16]


def predict_image_tidiness(
    image_rgb: np.ndarray,
    model,
    metrics: dict[str, Any],
    source_name: str,
) -> dict[str, Any]:
    """Menjalankan ekstraksi 42 fitur dan inferensi Extra Trees tanpa mengubah logika model."""
    feature_names: list[str] = metrics.get("feature_names", get_feature_names())
    classes: list[str] = metrics.get("classes", ["berantakan", "rapi"])

    views = generate_diagnostic_views(image_rgb)
    vec: np.ndarray = extract_feature_vector(image_rgb)

    X_input = vec.reshape(1, -1)
    pred_idx: int = int(model.predict(X_input)[0])
    pred_raw_label: str = classes[pred_idx]
    probas: np.ndarray = model.predict_proba(X_input)[0]

    display_classes = [format_display_label(c) for c in classes]
    display_label = format_display_label(pred_raw_label)
    confidence_pct = float(np.max(probas)) * 100.0

    return {
        "signature": compute_image_signature(image_rgb, source_name),
        "source_name": source_name,
        "raw_label": pred_raw_label,
        "display_label": display_label,
        "is_tidy": pred_raw_label.lower() == "rapi",
        "confidence_pct": confidence_pct,
        "display_classes": display_classes,
        "probas": probas,
        "views": views,
        "feature_names": feature_names,
        "feature_vector": vec,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def _classify_feature_group(name: str) -> str:
    """Mengelompokkan nama fitur ke dalam 7 kategori ekstraksi fitur."""
    if name.startswith("edge"):
        return "Canny Edge"
    if name.startswith("glcm"):
        return "GLCM Tekstur"
    if any(name.endswith(f"_{c}") for c in ("r", "g", "b")):
        return "Warna RGB"
    if any(name.endswith(f"_{c}") for c in ("h", "s", "v")):
        return "Warna HSV"
    if name.startswith("lbp"):
        return "LBP Histogram"
    if name.startswith("spatial"):
        return "Tata Letak Spasial"
    if name.startswith("hough") or name.startswith("contour"):
        return "Geometri & Kontur"
    return "Lainnya"


# ===========================================================================
# INISIALISASI SESSION STATE
# ===========================================================================

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None


# ===========================================================================
# SIDEBAR
# ===========================================================================

with st.sidebar:
    render_sidebar_brand(APP_CONFIG)

    st.markdown("### ⚙️ Informasi Model")
    if loaded is None:
        st.warning(
            "Model belum tersedia. Jalankan:\n"
            "```\n"
            "python prepare_dataset.py\n"
            "python train_model.py\n"
            "```"
        )
    else:
        _, metrics_sidebar = loaded
        agg_sb = metrics_sidebar.get("aggregate_metrics", {})
        st.markdown(f"**Algoritma:** `{metrics_sidebar.get('algorithm', 'ExtraTreesClassifier')}`")
        col_sb1, col_sb2 = st.columns(2)
        with col_sb1:
            st.metric("Akurasi", f"{agg_sb.get('accuracy', 0):.2%}")
        with col_sb2:
            st.metric("ROC-AUC", f"{agg_sb.get('roc_auc', 0):.2%}")
        st.caption(
            f"Sampel latih: **{metrics_sidebar.get('n_samples', 184)} citra** • "
            f"Fitur: **{len(metrics_sidebar.get('feature_names', []))} dimensi**"
        )

    st.markdown("---")
    st.markdown("### 🎛️ Pengaturan Tampilan")
    show_gauge = st.checkbox("Tampilkan Gauge Confidence", value=True)
    show_diagnostics = st.checkbox("Tampilkan Diagnostik & 42 Fitur", value=True)

    st.markdown("---")
    render_sidebar_about(APP_CONFIG)


# ===========================================================================
# HERO HEADER & NAVIGASI TABS
# ===========================================================================

render_hero_header(APP_CONFIG)

tab_prediksi, tab_performa, tab_dataset, tab_panduan = st.tabs(
    ["🔍 Prediksi", "📊 Performa Model", "🗂️ Tentang Dataset", "📖 Panduan"]
)


# ===========================================================================
# TAB 1: HALAMAN PREDIKSI
# ===========================================================================

with tab_prediksi:
    if loaded is None:
        st.error(
            "⚠️ **Model Extra Trees belum tersedia.** "
            "Pastikan file `models/extra_trees.joblib` dan `models/metrics.json` ada, "
            "atau jalankan `python prepare_dataset.py` lalu `python train_model.py`."
        )
    else:
        model_obj, metrics_obj = loaded
        palette = APP_CONFIG["palette"]

        col_input, col_output = st.columns([1.0, 1.15], gap="large")

        image_rgb_input: np.ndarray | None = None
        source_label: str = "gambar"

        with col_input:
            st.markdown('<div class="ui-card">', unsafe_allow_html=True)
            st.markdown("#### 📥 Masukan Gambar Sepatu")
            input_mode = st.radio(
                "Pilih metode input:",
                ("Upload Gambar", "Ambil Foto via Webcam", "Kamera ESP32-CAM (WiFi/IP)"),
                horizontal=True,
            )

            if input_mode == "Upload Gambar":
                uploaded = st.file_uploader(
                    "Seret & lepas atau pilih file gambar sepatu (JPG, JPEG, PNG)",
                    type=["jpg", "jpeg", "png"],
                    help="Format didukung: JPG, JPEG, PNG",
                )
                if uploaded is not None:
                    try:
                        pil_img = Image.open(uploaded)
                        image_rgb_input = pil_to_rgb(pil_img)
                        source_label = uploaded.name
                    except Exception as exc:
                        st.error(f"Gagal membaca gambar yang diunggah: {exc}")

            elif input_mode == "Ambil Foto via Webcam":
                camera_photo = st.camera_input("Arahkan kamera ke area sepatu, lalu ambil foto:")
                if camera_photo is not None:
                    try:
                        pil_img = Image.open(camera_photo)
                        image_rgb_input = pil_to_rgb(pil_img)
                        source_label = "webcam_capture.jpg"
                    except Exception as exc:
                        st.error(f"Gagal memproses foto webcam: {exc}")

            else:
                st.session_state.setdefault("esp32_url_widget", "http://192.168.4.1")
                st.session_state.setdefault("esp32_auto_led", True)

                esp32_url_input = st.text_input(
                    "Alamat URL ESP32-CAM (ShoeSense-CAM)",
                    key="esp32_url_widget",
                    help="Default Hotspot AP: http://192.168.4.1 | Hostname WiFi kelas: http://shoesense-cam.local",
                )
                auto_led_enabled = st.checkbox(
                    "Aktifkan LED indikator otomatis (NYALA jika Tidak Rapi, MATI jika Rapi)",
                    key="esp32_auto_led",
                )
                st.caption(
                    "📡 Konek ke WiFi **ShoeSense-CAM** (password: `shoesense`) atau klik **Cari Otomatis** "
                    "jika berada di WiFi kelas yang sama (UDP port `4210`)."
                )

                col_disc1, col_disc2 = st.columns(2)
                with col_disc1:
                    discover_clicked = st.button("🔍 Cari Otomatis", key="btn_esp32_discover", use_container_width=True)
                with col_disc2:
                    status_clicked = st.button("📶 Cek Status", key="btn_esp32_status", use_container_width=True)

                if discover_clicked:
                    with st.spinner("Mencari ESP32-CAM (UDP 4210, 192.168.4.1, shoesense-cam.local)…"):
                        found_url, status_info = discover_esp32_cam()
                    if found_url:
                        st.session_state["esp32_url_widget"] = found_url
                        st.session_state["esp32_status_info"] = status_info
                        st.session_state["esp32_discover_msg"] = f"ESP32-CAM ditemukan di `{found_url}`"
                        st.rerun()
                    else:
                        st.session_state.pop("esp32_discover_msg", None)
                        st.warning(
                            "ESP32-CAM tidak ditemukan otomatis. Pastikan laptop terhubung ke WiFi "
                            "`ShoeSense-CAM` (`http://192.168.4.1`) atau berada di WiFi 2.4 GHz yang sama."
                        )

                if st.session_state.get("esp32_discover_msg"):
                    st.success(st.session_state["esp32_discover_msg"])

                if status_clicked:
                    with st.spinner("Memeriksa status kamera ESP32-CAM…"):
                        status_info = check_esp32_status(esp32_url_input)
                    if status_info is not None:
                        st.session_state["esp32_status_info"] = status_info
                    else:
                        st.session_state.pop("esp32_status_info", None)
                        st.error("Tidak dapat menjangkau endpoint `/status` pada URL tersebut.")

                if st.session_state.get("esp32_status_info"):
                    info = st.session_state["esp32_status_info"]
                    st.info(
                        f"**Status ESP32:** `device_id={info.get('device_id', '-')}` • "
                        f"`camera_ready={info.get('camera_ready', '-')}` • "
                        f"`ip={info.get('ip', '-')}` • `rssi={info.get('rssi', '-')} dBm`"
                    )

                capture_predict_clicked = st.button(
                    "📸 Ambil Foto & Prediksi dari ESP32",
                    key="btn_esp32_capture_predict",
                    use_container_width=True,
                )
                col_e1, col_e2 = st.columns(2)
                with col_e1:
                    capture_only_clicked = st.button("📷 Ambil Foto Saja", key="btn_esp32_capture", use_container_width=True)
                with col_e2:
                    if st.button("🗑️ Reset", key="btn_esp32_reset", use_container_width=True):
                        st.session_state.pop("esp32_image", None)
                        st.session_state.pop("esp32_resolved_url", None)
                        st.session_state.pop("esp32_led_feedback", None)

                if capture_predict_clicked or capture_only_clicked:
                    try:
                        with st.spinner("Mengambil foto JPEG dari ESP32-CAM (`/capture`)…"):
                            pil_img, resolved_url = fetch_esp32_image(esp32_url_input)
                        captured_rgb = pil_to_rgb(pil_img)
                        st.session_state["esp32_image"] = captured_rgb
                        st.session_state["esp32_resolved_url"] = resolved_url
                        st.success(f"Foto berhasil diambil dari `{resolved_url}`")

                        if capture_predict_clicked:
                            with st.spinner("Menjalankan model Extra Trees pada foto ESP32-CAM…"):
                                result = predict_image_tidiness(
                                    captured_rgb,
                                    model_obj,
                                    metrics_obj,
                                    resolved_url,
                                )
                            st.session_state["last_prediction"] = result
                            st.session_state["prediction_history"].insert(
                                0,
                                {
                                    "Nama File / Sumber": result["source_name"],
                                    "Label": result["display_label"],
                                    "Confidence (%)": round(result["confidence_pct"], 2),
                                    "Waktu": result["timestamp"],
                                },
                            )
                            if auto_led_enabled:
                                led_ok, led_msg = set_esp32_led(esp32_url_input, state_on=not result["is_tidy"])
                                st.session_state["esp32_led_feedback"] = (led_ok, led_msg)
                            else:
                                st.session_state.pop("esp32_led_feedback", None)
                    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                        st.error(
                            f"Gagal terhubung ke ESP32-CAM: {exc}. "
                            "Pastikan WiFi laptop terhubung ke `ShoeSense-CAM` dan URL `http://192.168.4.1` dapat diakses."
                        )

                if st.session_state.get("esp32_led_feedback"):
                    led_ok, led_msg = st.session_state["esp32_led_feedback"]
                    if led_ok:
                        st.caption(f"💡 {led_msg}")
                    else:
                        st.warning(led_msg)

                if "esp32_image" in st.session_state:
                    image_rgb_input = st.session_state["esp32_image"]
                    source_label = st.session_state.get("esp32_resolved_url", "esp32_cam.jpg")

            st.markdown("</div>", unsafe_allow_html=True)

            # Pratinjau gambar & tombol Prediksi
            if image_rgb_input is not None:
                st.image(
                    image_rgb_input,
                    caption=f"Pratinjau: {source_label} ({image_rgb_input.shape[1]}×{image_rgb_input.shape[0]} px)",
                    use_container_width=True,
                )
                predict_clicked = st.button("🚀 Prediksi Kerapihan Sepatu", use_container_width=True)
                if predict_clicked:
                    with st.spinner("Mengekstraksi 42 fitur dan menjalankan model Extra Trees…"):
                        result = predict_image_tidiness(
                            image_rgb_input,
                            model_obj,
                            metrics_obj,
                            source_label,
                        )
                    st.session_state["last_prediction"] = result
                    st.session_state["prediction_history"].insert(
                        0,
                        {
                            "Nama File / Sumber": result["source_name"],
                            "Label": result["display_label"],
                            "Confidence (%)": round(result["confidence_pct"], 2),
                            "Waktu": result["timestamp"],
                        },
                    )
                    if input_mode == "Kamera ESP32-CAM (WiFi/IP)" and st.session_state.get("esp32_auto_led", True):
                        led_ok, led_msg = set_esp32_led(
                            st.session_state.get("esp32_url_widget", "http://192.168.4.1"),
                            state_on=not result["is_tidy"],
                        )
                        st.session_state["esp32_led_feedback"] = (led_ok, led_msg)
            else:
                render_empty_state(
                    "Belum Ada Gambar Dipilih",
                    "Unggah foto sepatu, ambil lewat webcam, atau hubungkan kamera ESP32-CAM pada panel di atas.",
                    icon="🖼️",
                )

        # Kolom kanan: hasil klasifikasi
        with col_output:
            last_pred = st.session_state.get("last_prediction")
            current_sig = (
                compute_image_signature(image_rgb_input, source_label)
                if image_rgb_input is not None
                else None
            )

            if last_pred is None:
                render_empty_state(
                    "Menunggu Prediksi",
                    "Pilih gambar sepatu di kolom kiri lalu tekan tombol 'Prediksi Kerapihan Sepatu' untuk melihat hasil analisis.",
                    icon="👟",
                )
            elif current_sig is not None and last_pred["signature"] != current_sig:
                render_empty_state(
                    "Gambar Baru Siap Dianalisis",
                    "Anda telah memilih gambar baru. Tekan tombol 'Prediksi Kerapihan Sepatu' di kolom kiri untuk memperbarui hasil.",
                    icon="✨",
                )
            else:
                render_prediction_card(
                    display_label=last_pred["display_label"],
                    is_tidy=last_pred["is_tidy"],
                    confidence_pct=last_pred["confidence_pct"],
                    palette=palette,
                )

                if show_gauge:
                    fig_gauge = create_confidence_gauge(
                        last_pred["confidence_pct"],
                        last_pred["is_tidy"],
                        palette,
                    )
                    st.plotly_chart(fig_gauge, use_container_width=True, theme="streamlit")
                else:
                    st.progress(
                        min(max(last_pred["confidence_pct"] / 100.0, 0.0), 1.0),
                        text=f"Tingkat Keyakinan: {last_pred['confidence_pct']:.1f}%",
                    )

                fig_prob = create_probability_bar(
                    last_pred["display_classes"],
                    last_pred["probas"],
                    palette,
                )
                st.plotly_chart(fig_prob, use_container_width=True, theme="streamlit")

        # Diagnostik visual & rincian 42 fitur
        last_pred = st.session_state.get("last_prediction")
        if last_pred is not None and show_diagnostics:
            st.markdown("---")
            st.markdown("### 🔬 Diagnostik Citra & Ekstraksi Fitur")
            views = last_pred["views"]
            v1, v2, v3 = st.columns(3, gap="medium")
            with v1:
                if image_rgb_input is not None and last_pred["signature"] == compute_image_signature(image_rgb_input, source_label):
                    st.image(image_rgb_input, caption="Gambar Asli (RGB)", use_container_width=True)
                else:
                    st.info("Gambar asli berasal dari sesi prediksi sebelumnya.")
            with v2:
                st.image(views["gray"], caption="Grayscale (Input GLCM & LBP)", use_container_width=True)
            with v3:
                st.image(views["edges"], caption="Deteksi Tepi Canny (Ambang Adaptif)", use_container_width=True)

            with st.expander("🔎 Lihat Rincian 42 Nilai Fitur", expanded=False):
                feat_df = pd.DataFrame(
                    {
                        "Nama Fitur": last_pred["feature_names"],
                        "Kelompok": [_classify_feature_group(n) for n in last_pred["feature_names"]],
                        "Nilai": np.round(last_pred["feature_vector"], 6),
                    }
                )
                st.dataframe(feat_df, use_container_width=True, hide_index=True)

        # Riwayat Prediksi
        st.markdown("---")
        st.markdown("### 📜 Riwayat Prediksi")
        history_list: list[dict[str, Any]] = st.session_state["prediction_history"]
        if not history_list:
            st.info("Belum ada riwayat prediksi pada sesi ini.")
        else:
            hist_df = pd.DataFrame(history_list)
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

            col_h1, col_h2, _ = st.columns([1.2, 1.2, 3])
            with col_h1:
                csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Unduh Riwayat CSV",
                    data=csv_bytes,
                    file_name="riwayat_prediksi_sepatu.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with col_h2:
                if st.button("🗑️ Hapus Riwayat", key="btn_clear_history", use_container_width=True):
                    st.session_state["prediction_history"] = []
                    st.rerun()


# ===========================================================================
# TAB 2: HALAMAN PERFORMA MODEL
# ===========================================================================

with tab_performa:
    st.markdown("### 📈 Metrik Evaluasi Model (Nested 5-Fold Stratified CV)")

    palette = APP_CONFIG["palette"]
    fb = APP_CONFIG["fallback_metrics"]

    if loaded is not None:
        _, perf_metrics = loaded
        agg = perf_metrics.get("aggregate_metrics", fb)
        cm_data = perf_metrics.get("confusion_matrix", fb["confusion_matrix"])
        raw_classes = perf_metrics.get("classes", ["berantakan", "rapi"])
        cm_labels = [format_display_label(c) for c in raw_classes]
        top_fi = perf_metrics.get("top_feature_importance", [])
        fold_data = perf_metrics.get("fold_metrics", [])
        best_params = perf_metrics.get("best_params_final", {})
    else:
        agg = fb
        cm_data = fb["confusion_matrix"]
        cm_labels = ["Tidak Rapi", "Rapi"]
        top_fi = []
        fold_data = []
        best_params = {}
        st.warning("Menggunakan nilai fallback konfigurasi karena `models/metrics.json` belum ditemukan.")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy (OOF)", f"{agg.get('accuracy', 0):.2%}")
    m2.metric("Precision Makro", f"{agg.get('precision_macro', 0):.2%}")
    m3.metric("Recall Makro", f"{agg.get('recall_macro', 0):.2%}")
    m4.metric("F1-Score Makro", f"{agg.get('f1_macro', 0):.2%}")
    m5.metric("ROC-AUC", f"{agg.get('roc_auc', 0):.2%}")

    st.write("")
    c_cm, c_roc = st.columns(2, gap="large")
    with c_cm:
        fig_cm = create_confusion_matrix_heatmap(cm_data, cm_labels, palette)
        st.plotly_chart(fig_cm, use_container_width=True, theme="streamlit")
    with c_roc:
        roc_cfg = APP_CONFIG["roc_curve_placeholder"]
        fig_roc = create_roc_curve_chart(
            roc_cfg["fpr"],
            roc_cfg["tpr"],
            float(agg.get("roc_auc", fb["roc_auc"])),
            palette,
        )
        st.plotly_chart(fig_roc, use_container_width=True, theme="streamlit")
        st.caption(roc_cfg["note"])

    if top_fi:
        st.markdown("---")
        fig_fi = create_feature_importance_chart(top_fi, palette)
        st.plotly_chart(fig_fi, use_container_width=True, theme="streamlit")

    if fold_data or best_params:
        with st.expander("📋 Detail Evaluasi per Fold & Hyperparameter Terbaik"):
            if fold_data:
                st.plotly_chart(
                    create_fold_performance_chart(fold_data, palette),
                    use_container_width=True,
                    theme="streamlit",
                )
                fold_df = pd.DataFrame(fold_data)
                for col in ["accuracy", "f1_macro", "best_cv_f1_macro"]:
                    if col in fold_df.columns:
                        fold_df[col] = fold_df[col].round(4)
                st.dataframe(fold_df, use_container_width=True, hide_index=True)
            if best_params:
                st.markdown("**Hyperparameter Final Terbaik (`GridSearchCV`):**")
                st.dataframe(
                    pd.DataFrame(list(best_params.items()), columns=["Hyperparameter", "Nilai"]),
                    use_container_width=True,
                    hide_index=True,
                )


# ===========================================================================
# TAB 3: HALAMAN TENTANG DATASET
# ===========================================================================

with tab_dataset:
    ds_info = APP_CONFIG["dataset_info"]
    palette = APP_CONFIG["palette"]

    st.markdown("### 🗂️ Ringkasan Dataset Kerapihan Sepatu")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Citra Unik", f"{ds_info['total_images']} Citra")
    d2.metric("Kelas Rapi", f"{ds_info['class_counts']['Rapi']} Citra")
    d3.metric("Kelas Tidak Rapi", f"{ds_info['class_counts']['Tidak Rapi']} Citra")
    d4.metric("Ukuran Pra-pemrosesan", ds_info["resolution"])

    st.write("")
    col_ds1, col_ds2 = st.columns([1.0, 1.15], gap="large")
    with col_ds1:
        fig_donut = create_dataset_donut_chart(ds_info["class_counts"], palette)
        st.plotly_chart(fig_donut, use_container_width=True, theme="streamlit")

    with col_ds2:
        st.markdown(
            f"""
            <div class="ui-card">
                <h4>🔬 Alur Pra-pemrosesan & Ekstraksi Fitur</h4>
                <p>
                    • <strong>Deduplikasi:</strong> Pembersihan citra identik menggunakan hash
                      <strong>{ds_info["dedup_method"]}</strong> sebelum pelatihan.<br>
                    • <strong>Standarisasi Ukuran:</strong> Setiap gambar diubah ke resolusi
                      <strong>{ds_info["resolution"]}</strong> menggunakan interpolasi <code>INTER_AREA</code>.<br>
                    • <strong>Total Fitur:</strong> <strong>{ds_info["n_features"]} fitur citra</strong> dari
                      7 kelompok: Canny Edge (3), GLCM Tekstur (6), Statistik RGB (9), Statistik HSV (6),
                      LBP Histogram (10), Tata Letak Spasial (4), serta Garis Hough & Kontur (4).<br>
                    • <strong>Skema Evaluasi:</strong> <strong>{ds_info["cv_scheme"]}</strong> untuk menjaga
                      proporsi kelas tetap seimbang di setiap fold.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 🖼️ Galeri Contoh Gambar Tiap Kelas")
    render_sample_gallery(GALLERY_DIR)


# ===========================================================================
# TAB 4: HALAMAN PANDUAN
# ===========================================================================

with tab_panduan:
    st.markdown("### 📖 Panduan Pengambilan Foto yang Baik")
    render_guide_cards()

    st.write("")
    with st.expander("🧭 Cara Menggunakan Dashboard Prediksi", expanded=True):
        st.markdown(
            """
            1. Buka tab **🔍 Prediksi**.
            2. Pilih sumber gambar:
               - **Upload Gambar**: seret & lepas file `.jpg`, `.jpeg`, atau `.png`.
               - **Ambil Foto via Webcam**: gunakan kamera perangkat Anda langsung dari browser.
               - **Kamera ESP32-CAM (WiFi/IP)**: sambungkan WiFi laptop ke **ShoeSense-CAM** (password: `shoesense`), gunakan URL default `http://192.168.4.1` (atau klik **Cari Otomatis** bila memakai WiFi kelas / `http://shoesense-cam.local`), lalu klik **Ambil Foto & Prediksi dari ESP32**. LED indikator merah di ESP32 otomatis menyala jika hasil **Tidak Rapi**.
            3. Tekan tombol **🚀 Prediksi Kerapihan Sepatu**.
            4. Amati kartu hasil (**Rapi** / **Tidak Rapi**), grafik *Confidence*, probabilitas kelas, dan unduh tabel riwayat prediksi dalam format CSV bila diperlukan.
            """
        )

    with st.expander("❓ Penjelasan Output Model & Keterbatasan"):
        st.markdown(
            """
            - **Skor Confidence** menunjukkan persentase suara pohon keputusan (*Extra Trees*) terhadap kelas terpilih.
            - **Kondisi optimal** tercapai bila foto memiliki pencahayaan cukup, tidak buram (*motion blur*), dan memperlihatkan seluruh area rak atau barisan sepatu.
            - Jika hasil prediksi meragukan (confidence mendekati 50%), disarankan mengambil ulang gambar dengan sudut pandang depan yang lebih jelas.
            """
        )


# ===========================================================================
# FOOTER
# ===========================================================================

render_footer(APP_CONFIG)
