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
import streamlit.components.v1 as components
from PIL import Image

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

from src.audio_alert import (  # noqa: E402
    NOTIF_AUDIO_PATH,
    LocalAudioAlarmWorker,
    is_running_in_container,
    load_notification_base64,
)

from src.camera_manager import (  # noqa: E402
    CAPTURES_CAMO_DIR,
    CAPTURES_ESP32_DIR,
    CameraDevice,
    DualCameraHub,
    default_esp32_url_from_env,
    enumerate_available_cameras,
)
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


@st.cache_resource
def get_camera_hub() -> DualCameraHub:
    """Mengelola instance singleton DualCameraHub untuk live view Camo + ESP32 dan auto-capture."""
    return DualCameraHub()


camera_hub = get_camera_hub()


@st.cache_resource
def get_audio_alarm() -> LocalAudioAlarmWorker:
    """Mengelola instance singleton pekerja audio peringatan (`notifikasi.mpeg`)."""
    return LocalAudioAlarmWorker()


@st.cache_resource
def get_notification_audio_b64() -> str | None:
    """Memuat `notifikasi.mpeg` dalam format Base64 untuk pemutar audio browser."""
    return load_notification_base64()


audio_alarm = get_audio_alarm()
notif_audio_b64 = get_notification_audio_b64()


def _resolve_audio_targets() -> tuple[bool, bool]:
    """Menentukan target output audio (use_local_speaker, use_browser_audio)."""
    mode = st.session_state.get("audio_output_mode", "Otomatis (Speaker Lokal / Browser)")
    if mode == "Speaker Laptop (Windows)":
        return True, False
    if mode == "Browser (Web Audio)":
        return False, True
    if mode == "Speaker + Browser":
        return True, True
    local_capable = audio_alarm.can_play_local() and not is_running_in_container()
    return (True, False) if local_capable else (False, True)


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
if "browser_audio_nonce" not in st.session_state:
    st.session_state["browser_audio_nonce"] = 0
if "browser_play_pending" not in st.session_state:
    st.session_state["browser_play_pending"] = False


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
    st.markdown("### 🔊 Audio Peringatan")
    audio_enabled = st.checkbox(
        "Putar `notifikasi.mpeg` (1x tiap prediksi Tidak Rapi)",
        value=True,
        key="audio_enabled",
    )
    audio_mode = st.selectbox(
        "Output Audio:",
        (
            "Otomatis (Speaker Lokal / Browser)",
            "Speaker Laptop (Windows)",
            "Browser (Web Audio)",
            "Speaker + Browser",
        ),
        key="audio_output_mode",
    )
    a_col1, a_col2 = st.columns(2)
    with a_col1:
        if st.button("🔊 Tes Audio", key="btn_test_audio", use_container_width=True):
            use_l, use_b = _resolve_audio_targets()
            if use_l:
                ok_test, msg_test = audio_alarm.play_once_test()
                if ok_test:
                    st.toast(msg_test)
                else:
                    st.warning(msg_test)
            if use_b or not use_l:
                st.session_state["browser_test_audio"] = True
                st.session_state["browser_audio_nonce"] += 1
    with a_col2:
        if st.button("🔇 Stop Audio", key="btn_stop_audio", use_container_width=True):
            st.session_state["browser_play_pending"] = False
            audio_alarm.stop_playback()
            st.rerun()

    if not NOTIF_AUDIO_PATH.exists():
        st.warning("File `notifikasi.mpeg` tidak ditemukan di root folder.")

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
    [
        "🔍 Live View & Prediksi",
        "📊 Performa Model",
        "🗂️ Tentang Dataset",
        "📖 Panduan",
    ]
)


def _format_conn_badge(status_text: str, connected: bool) -> str:
    if connected:
        return f"🟢 **{status_text}**"
    if "Menyambung" in status_text or "Menghubungkan" in status_text:
        return f"🟡 **{status_text}**"
    if status_text in ("Nonaktif", "Alamat IP belum diisi", "Perangkat tidak dipilih"):
        return f"⚪ **{status_text}**"
    return f"🔴 **{status_text}**"


def _record_prediction_result(
    res: dict[str, Any],
    image_rgb: np.ndarray,
    source_key: str = "manual",
    esp32_url_for_led: str | None = None,
) -> None:
    """Menyimpan hasil prediksi terbaru, memutar `notifikasi.mpeg` 1x jika Tidak Rapi, & atur LED."""
    st.session_state["last_prediction"] = res
    st.session_state["last_predicted_image"] = image_rgb
    st.session_state["prediction_history"].insert(
        0,
        {
            "Nama File / Sumber": res["source_name"],
            "Label": res["display_label"],
            "Confidence (%)": round(res["confidence_pct"], 2),
            "Waktu": res["timestamp"],
        },
    )

    if not res["is_tidy"] and st.session_state.get("audio_enabled", True):
        use_local, use_browser = _resolve_audio_targets()
        if use_local:
            audio_alarm.trigger_once()
        if use_browser:
            st.session_state["browser_play_pending"] = True
            st.session_state["browser_audio_nonce"] = st.session_state.get("browser_audio_nonce", 0) + 1
    elif res["is_tidy"]:
        st.session_state["browser_play_pending"] = False
        audio_alarm.stop_playback()

    if esp32_url_for_led and st.session_state.get("esp32_auto_led", True):
        led_ok, led_msg = set_esp32_led(esp32_url_for_led, state_on=not res["is_tidy"], timeout=1.5)
        st.session_state["esp32_led_feedback"] = (led_ok, led_msg)
    elif esp32_url_for_led is not None:
        st.session_state.pop("esp32_led_feedback", None)


# ===========================================================================
# TAB 1: LIVE VIEW + AUTO CAPTURE (15s) + PREDIKSI TERPADU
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

        col_input, col_output = st.columns([1.15, 1.0], gap="large")

        image_rgb_input: np.ndarray | None = None
        source_label: str = "gambar"

        with col_input:
            st.markdown('<div class="ui-card">', unsafe_allow_html=True)
            st.markdown("#### 📹 Sumber Gambar & Live View")
            input_mode = st.radio(
                "Pilih mode input:",
                ("Live Kamera (Camo & ESP32)", "Upload Gambar", "Webcam Browser (Alternatif)"),
                horizontal=True,
                key="unified_input_mode",
            )

            if input_mode == "Live Kamera (Camo & ESP32)":
                if "detected_cameras" not in st.session_state:
                    st.session_state["detected_cameras"] = enumerate_available_cameras()
                st.session_state.setdefault("live_esp32_url", default_esp32_url_from_env())
                st.session_state.setdefault("esp32_auto_led", True)

                # Pengaturan Sumber Camo & ESP32 ringkas
                cfg_c1, cfg_c2 = st.columns(2, gap="medium")

                with cfg_c1:
                    h_cam1, h_cam2 = st.columns([3, 1])
                    with h_cam1:
                        camo_enabled = st.checkbox("📱 Camo (Default)", value=True, key="live_camo_enabled")
                    with h_cam2:
                        if st.button("🔄", key="btn_refresh_cams", help="Muat ulang daftar kamera", use_container_width=True):
                            st.session_state["detected_cameras"] = enumerate_available_cameras()
                            st.rerun()

                    cam_list: list[CameraDevice] = st.session_state["detected_cameras"]
                    selected_cam_device: CameraDevice | None = None
                    if not cam_list:
                        st.warning("Camo belum terdeteksi. Buka aplikasi Camo lalu klik 🔄.")
                    else:
                        cam_labels = [d.display_label for d in cam_list]
                        default_idx = next((i for i, d in enumerate(cam_list) if d.is_camo), 0)
                        chosen_label = st.selectbox(
                            "Pilih Kamera:",
                            options=cam_labels,
                            index=default_idx,
                            key="live_camo_select",
                            label_visibility="collapsed",
                        )
                        selected_cam_device = cam_list[cam_labels.index(chosen_label)]
                    camera_hub.camo_worker.configure(selected_cam_device, enabled=camo_enabled)

                with cfg_c2:
                    esp_enabled = st.checkbox("📡 ESP32-CAM (Wi-Fi)", value=True, key="live_esp32_enabled")
                    e_u1, e_u2 = st.columns([3, 1])
                    with e_u1:
                        live_esp32_url = st.text_input(
                            "Alamat IP/URL ESP32:",
                            key="live_esp32_url",
                            placeholder="IP/URL (mis. 192.168.4.1)",
                            label_visibility="collapsed",
                        )
                    with e_u2:
                        if st.button("🔍", key="btn_live_esp_discover", help="Cari otomatis ESP32-CAM (UDP 4210)", use_container_width=True):
                            found_url, _ = discover_esp32_cam()
                            if found_url:
                                st.session_state["live_esp32_url"] = found_url
                                st.session_state["live_esp_found_msg"] = f"ESP32 ditemukan: `{found_url}`"
                                st.rerun()
                            else:
                                st.session_state["live_esp_found_msg"] = "ESP32 tidak ditemukan otomatis; isi IP manual."
                    if st.session_state.get("live_esp_found_msg"):
                        st.caption(st.session_state["live_esp_found_msg"])
                    st.checkbox("Auto LED ESP32 (merah saat Tidak Rapi)", key="esp32_auto_led")
                    camera_hub.esp32_worker.configure(live_esp32_url, enabled=esp_enabled)

                st.markdown("---")
                # Pengaturan Interval Otomatis (default 15 detik / kelipatannya) & Kontrol
                int_col1, int_col2 = st.columns([1.2, 1.0], gap="medium")
                with int_col1:
                    interval_mode = st.radio(
                        "Interval Pengambilan & Prediksi Otomatis:",
                        ("Kelipatan 15 Detik", "Kelipatan 5 Detik", "Manual (Detik)"),
                        horizontal=True,
                        key="interval_mode_radio",
                    )
                    if interval_mode == "Kelipatan 15 Detik":
                        selected_interval = int(
                            st.selectbox(
                                "Pilih Interval (detik):",
                                options=[15, 30, 45, 60, 90, 120],
                                index=0,
                                key="interval_15_select",
                            )
                        )
                    elif interval_mode == "Kelipatan 5 Detik":
                        selected_interval = int(
                            st.selectbox(
                                "Pilih Interval (detik):",
                                options=[5, 10, 15, 20, 25, 30, 45, 60],
                                index=2,
                                key="interval_5_select",
                            )
                        )
                    else:
                        selected_interval = int(
                            st.number_input(
                                "Interval Manual (min 1 detik):",
                                min_value=1,
                                max_value=3600,
                                value=15,
                                step=1,
                                key="interval_manual_input",
                            )
                        )
                    camera_hub.set_interval(selected_interval)

                with int_col2:
                    st.markdown("**Simpan & Prediksi Dari:**")
                    save_camo_target = st.checkbox("Camo (`captures/camo`)", value=camo_enabled, key="target_save_camo")
                    save_esp_target = st.checkbox("ESP32 (`captures/esp32`)", value=esp_enabled, key="target_save_esp32")
                    camera_hub.set_capture_targets(save_camo_target, save_esp_target)

                b_start, b_stop, b_manual = st.columns(3, gap="small")
                with b_start:
                    if st.button("▶️ Mulai Otomatis", key="btn_auto_start", use_container_width=True):
                        camera_hub.start_auto_capture(
                            selected_interval,
                            capture_camo=save_camo_target,
                            capture_esp32=save_esp_target,
                        )
                with b_stop:
                    if st.button("⏹️ Berhenti", key="btn_auto_stop", use_container_width=True):
                        camera_hub.stop_auto_capture()
                with b_manual:
                    if st.button("📷 Ambil Gambar", key="btn_manual_both", use_container_width=True):
                        target = (
                            "both"
                            if (save_camo_target and save_esp_target)
                            else ("camo" if save_camo_target else ("esp32" if save_esp_target else "none"))
                        )
                        if target != "none":
                            res_cap = camera_hub.capture_once(target=target, is_auto=False)
                            camo_snap_now = camera_hub.camo_worker.get_snapshot()
                            esp_snap_now = camera_hub.esp32_worker.get_snapshot()
                            if res_cap.get("camo") and camo_snap_now["frame"] is not None:
                                pred_res = predict_image_tidiness(
                                    camo_snap_now["frame"],
                                    model_obj,
                                    metrics_obj,
                                    f"Camo ({Path(res_cap['camo']).name})",
                                )
                                _record_prediction_result(pred_res, camo_snap_now["frame"], source_key="camo")
                            if res_cap.get("esp32") and esp_snap_now["frame"] is not None:
                                pred_res = predict_image_tidiness(
                                    esp_snap_now["frame"],
                                    model_obj,
                                    metrics_obj,
                                    f"ESP32 ({Path(res_cap['esp32']).name})",
                                )
                                _record_prediction_result(
                                    pred_res,
                                    esp_snap_now["frame"],
                                    source_key="esp32",
                                    esp32_url_for_led=live_esp32_url or None,
                                )
                            for err in res_cap.get("errors", []):
                                st.warning(err)

                st.markdown("</div>", unsafe_allow_html=True)

                # Fragment Live View + Auto-Predict
                @st.fragment(run_every=0.5)
                def render_unified_live_view() -> None:
                    # Proses antrean gambar yang baru diambil otomatis oleh scheduler
                    pending_items = camera_hub.pop_pending_predictions()
                    if pending_items:
                        for item in pending_items:
                            src_tag = "Camo" if item["source"] == "camo" else "ESP32"
                            pred_res = predict_image_tidiness(
                                item["frame"],
                                model_obj,
                                metrics_obj,
                                f"{src_tag} Otomatis ({item['file_name']})",
                            )
                            _record_prediction_result(
                                pred_res,
                                item["frame"],
                                source_key=item["source"],
                                esp32_url_for_led=(live_esp32_url or None) if item["source"] == "esp32" else None,
                            )
                        st.rerun(scope="app")

                    camo_snap = camera_hub.camo_worker.get_snapshot()
                    esp_snap = camera_hub.esp32_worker.get_snapshot()
                    sched = camera_hub.get_scheduler_state()

                    if sched["auto_running"]:
                        cd = sched["countdown"]
                        cd_txt = f"{cd:.1f} dtk lagi" if cd is not None else "memproses..."
                        st.info(
                            f"🟢 **Prediksi Otomatis AKTIF** (Interval: **{sched['interval_seconds']} dtk** · "
                            f"Berikutnya: **{cd_txt}**) | Tersimpan — Camo: **{sched['camo_saved_count']}**, "
                            f"ESP32: **{sched['esp32_saved_count']}**"
                        )
                    else:
                        st.caption(
                            f"⏸️ Otomatis berhenti (Interval: **{sched['interval_seconds']} dtk**) | "
                            f"Tersimpan sesi ini — Camo: **{sched['camo_saved_count']}**, ESP32: **{sched['esp32_saved_count']}**"
                        )

                    # Tampilkan live feed berdampingan jika keduanya aktif, atau penuh jika hanya satu aktif
                    show_camo = camo_snap["enabled"]
                    show_esp = esp_snap["enabled"]
                    if show_camo and show_esp:
                        lc1, lc2 = st.columns(2, gap="medium")
                    elif show_camo:
                        lc1, lc2 = st.container(), None
                    elif show_esp:
                        lc1, lc2 = None, st.container()
                    else:
                        lc1, lc2 = None, None
                        st.info("Aktifkan minimal satu sumber kamera (Camo atau ESP32-CAM) di atas.")

                    if lc1 is not None:
                        with lc1:
                            st.markdown(
                                f"📱 **Camo:** {_format_conn_badge(camo_snap['status'], camo_snap['connected'])}"
                                + (f" · `{camo_snap['fps']:.1f} FPS`" if camo_snap["connected"] else "")
                            )
                            if camo_snap["error_message"]:
                                st.warning(camo_snap["error_message"])
                            if camo_snap["frame"] is not None:
                                st.image(camo_snap["frame"], use_container_width=True)
                            else:
                                render_empty_state(
                                    "Menunggu Camo",
                                    "Pastikan aplikasi Camo di laptop & HP menyala.",
                                    icon="📱",
                                )

                    if lc2 is not None:
                        with lc2:
                            st.markdown(
                                f"📡 **ESP32:** {_format_conn_badge(esp_snap['status'], esp_snap['connected'])}"
                                + (f" · `{esp_snap['fps']:.1f} FPS`" if esp_snap["connected"] else "")
                            )
                            if esp_snap["error_message"]:
                                st.warning(esp_snap["error_message"])
                            if esp_snap["frame"] is not None:
                                st.image(esp_snap["frame"], use_container_width=True)
                            else:
                                render_empty_state(
                                    "Menunggu ESP32-CAM",
                                    "Isi IP/URL ESP32-CAM pada pengaturan Wi-Fi di atas.",
                                    icon="📡",
                                )

                render_unified_live_view()

            elif input_mode == "Upload Gambar":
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
                st.markdown("</div>", unsafe_allow_html=True)

                if image_rgb_input is not None:
                    st.image(
                        image_rgb_input,
                        caption=f"Pratinjau: {source_label} ({image_rgb_input.shape[1]}×{image_rgb_input.shape[0]} px)",
                        use_container_width=True,
                    )
                    if st.button("🚀 Prediksi Kerapihan Sepatu", key="btn_pred_upload", use_container_width=True):
                        with st.spinner("Mengekstraksi 42 fitur dan menjalankan model Extra Trees…"):
                            result = predict_image_tidiness(image_rgb_input, model_obj, metrics_obj, source_label)
                        _record_prediction_result(result, image_rgb_input)

            else:
                st.caption(
                    "ℹ️ Opsi alternatif ini memakai kamera default browser. Untuk **Camo**, gunakan mode **Live Kamera (Camo & ESP32)**."
                )
                camera_photo = st.camera_input("Arahkan kamera ke area sepatu, lalu ambil foto:")
                if camera_photo is not None:
                    try:
                        pil_img = Image.open(camera_photo)
                        image_rgb_input = pil_to_rgb(pil_img)
                        source_label = "webcam_browser.jpg"
                    except Exception as exc:
                        st.error(f"Gagal memproses foto webcam: {exc}")
                st.markdown("</div>", unsafe_allow_html=True)

                if image_rgb_input is not None:
                    st.image(
                        image_rgb_input,
                        caption=f"Pratinjau: {source_label} ({image_rgb_input.shape[1]}×{image_rgb_input.shape[0]} px)",
                        use_container_width=True,
                    )
                    if st.button("🚀 Prediksi Kerapihan Sepatu", key="btn_pred_webcam", use_container_width=True):
                        with st.spinner("Mengekstraksi 42 fitur dan menjalankan model Extra Trees…"):
                            result = predict_image_tidiness(image_rgb_input, model_obj, metrics_obj, source_label)
                        _record_prediction_result(result, image_rgb_input)

        # Kolom kanan: hasil klasifikasi terpadu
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
                    "Tekan 'Mulai Otomatis' (setiap 15 detik/kelipatannya) atau 'Ambil Gambar' untuk langsung memprediksi kerapihan sepatu.",
                    icon="👟",
                )
            elif input_mode != "Live Kamera (Camo & ESP32)" and current_sig is not None and last_pred["signature"] != current_sig:
                render_empty_state(
                    "Gambar Baru Siap Dianalisis",
                    "Tekan tombol 'Prediksi Kerapihan Sepatu' di kolom kiri untuk memperbarui hasil.",
                    icon="✨",
                )
            else:
                st.caption(f"📌 Sumber terakhir: **{last_pred['source_name']}** · 🕒 {last_pred['timestamp']}")
                render_prediction_card(
                    display_label=last_pred["display_label"],
                    is_tidy=last_pred["is_tidy"],
                    confidence_pct=last_pred["confidence_pct"],
                    palette=palette,
                )

                if not last_pred["is_tidy"] and st.session_state.get("audio_enabled", True):
                    st.warning(
                        "🔔 **Notifikasi Audio (`notifikasi.mpeg`)** diputar 1x untuk hasil **Tidak Rapi** ini "
                        "(menunggu pengetesan berikutnya)."
                    )

                if st.session_state.get("esp32_led_feedback"):
                    led_ok, led_msg = st.session_state["esp32_led_feedback"]
                    if led_ok:
                        st.caption(f"💡 {led_msg}")
                    else:
                        st.warning(led_msg)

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

        # Pemutar HTML5 Audio browser (1x tanpa loop per deteksi Tidak Rapi atau saat Tes Audio)
        play_browser_now = st.session_state.pop("browser_play_pending", False) or st.session_state.pop("browser_test_audio", False)
        if notif_audio_b64 and play_browser_now:
            nonce = st.session_state.get("browser_audio_nonce", 0)
            components.html(
                f"""
                <!-- one-shot trigger #{nonce} -->
                <audio id="shoesense-alert-{nonce}" autoplay playsinline style="display:none;">
                    <source src="data:audio/mpeg;base64,{notif_audio_b64}" type="audio/mpeg" />
                </audio>
                <script>
                  (function() {{
                    const el = document.getElementById("shoesense-alert-{nonce}");
                    if (el) {{
                      el.play().catch(function() {{}});
                    }}
                  }})();
                </script>
                """,
                height=0,
            )

        # Diagnostik visual & rincian 42 fitur
        last_pred = st.session_state.get("last_prediction")
        if last_pred is not None and show_diagnostics:
            st.markdown("---")
            st.markdown("### 🔬 Diagnostik Citra & Ekstraksi Fitur")
            views = last_pred["views"]
            v1, v2, v3 = st.columns(3, gap="medium")
            with v1:
                last_img = st.session_state.get("last_predicted_image")
                if last_img is not None:
                    st.image(last_img, caption=f"Gambar Teranalisis ({last_pred['source_name']})", use_container_width=True)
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
            1. Buka tab **🔍 Live View & Prediksi** (semua kontrol *live view*, pengambilan otomatis, dan hasil prediksi berada dalam satu halaman).
            2. Pilih mode input:
               - **Live Kamera (Camo & ESP32)**: nyalakan **Camo** (default) dan/atau isi IP **ESP32-CAM** (atau klik **🔍**), pilih interval otomatis (**default 15 detik**, kelipatan 15, kelipatan 5, atau manual min 1 detik), lalu tekan **`▶️ Mulai Otomatis`** agar sistem otomatis mengambil gambar (`captures/camo/` & `captures/esp32/`) dan langsung menampilkan hasil prediksinya di kolom kanan. Tekan **`📷 Ambil Gambar`** untuk memicu ambil & prediksi manual kapan saja.
               - **Upload Gambar**: seret & lepas file `.jpg`, `.jpeg`, atau `.png`.
               - **Webcam Browser (Alternatif)**: opsi kamera bawaan browser bila diperlukan.
            3. Amati kartu hasil, *Confidence Gauge*, probabilitas kelas, diagnostik 3 panel, serta unduh riwayat prediksi sebagai CSV.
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
