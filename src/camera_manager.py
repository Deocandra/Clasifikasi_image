"""
src/camera_manager.py
Pengelola live view dual-kamera (Camo / kamera terdeteksi & ESP32-CAM WiFi)
serta penjadwal pengambilan gambar otomatis berbasis thread terpisah.

Fitur utama:
1. Deteksi daftar kamera terpasang beserta nama perangkat (tanpa menebak index).
   Kamera bernama 'Camo' otomatis diprioritaskan sebagai pilihan default.
2. Thread pekerja terpisah untuk Camo dan ESP32-CAM agar tidak saling macet,
   lengkap dengan status koneksi dan mekanisme auto-reconnect saat terputus.
3. Penjadwal pengambilan gambar otomatis (interval kelipatan 5 atau input manual >= 1s)
   dan tombol ambil manual, disimpan ke captures/camo dan captures/esp32
   dengan nama file ber-timestamp tanggal & jam.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

try:
    from cv2_enumerate_cameras import enumerate_cameras
except ImportError:  # pragma: no cover
    enumerate_cameras = None


ROOT_DIR = Path(__file__).resolve().parent.parent
CAPTURES_CAMO_DIR = ROOT_DIR / "captures" / "camo"
CAPTURES_ESP32_DIR = ROOT_DIR / "captures" / "esp32"


# ===========================================================================
# 1. DETEKSI PERANGKAT KAMERA (TANPA MENEBAK INDEX)
# ===========================================================================

@dataclass(frozen=True)
class CameraDevice:
    """Representasi satu perangkat kamera yang terdeteksi oleh sistem."""

    index: int
    name: str
    backend: int
    backend_name: str
    is_camo: bool

    @property
    def display_label(self) -> str:
        prefix = "📱 " if self.is_camo else "📷 "
        return f"{prefix}{self.name} (Index {self.index} · {self.backend_name})"


def enumerate_available_cameras() -> list[CameraDevice]:
    """Mendeteksi daftar kamera terpasang beserta namanya tanpa menebak index.

    Kamera yang mengandung nama 'camo' diprioritaskan di urutan pertama
    agar otomatis menjadi pilihan default saat tersedia.
    """
    if enumerate_cameras is None:
        return []

    if sys.platform.startswith("win"):
        # MSMF diperlukan agar virtual camera modern seperti Camo mengirim frame asli
        # (DSHOW sering menghasilkan frame hitam pada Camo); DSHOW tetap dipakai sebagai
        # fallback untuk perangkat DirectShow-only seperti OBS Virtual Camera.
        backends: list[tuple[int, str]] = [
            (cv2.CAP_MSMF, "MSMF"),
            (cv2.CAP_DSHOW, "DSHOW"),
        ]
    else:
        backends = [(cv2.CAP_ANY, "ANY")]

    seen_names: set[str] = set()
    devices: list[CameraDevice] = []

    for backend_id, backend_label in backends:
        try:
            found = enumerate_cameras(backend_id)
        except Exception:
            found = []

        for cam in found:
            cam_name = str(getattr(cam, "name", "") or f"Camera {cam.index}").strip()
            dedup_key = cam_name.lower()
            if dedup_key in seen_names:
                continue
            seen_names.add(dedup_key)
            devices.append(
                CameraDevice(
                    index=int(cam.index),
                    name=cam_name,
                    backend=int(backend_id),
                    backend_name=backend_label,
                    is_camo="camo" in dedup_key,
                )
            )

    # Prioritaskan Camo di urutan teratas tanpa mengubah urutan lainnya
    devices.sort(key=lambda d: (0 if d.is_camo else 1, d.index))
    return devices


# ===========================================================================
# 2. UTILITAS PENYIMPANAN & URL ESP32 (IP DIATUR PENGGUNA, BUKAN HARDCODE)
# ===========================================================================

def normalize_esp32_base_url(raw_url: str) -> str:
    """Menormalisasi input alamat IP/URL ESP32 menjadi base URL valid tanpa endpoint."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise ValueError("Alamat IP/URL ESP32 belum diisi pada pengaturan.")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Format IP/URL ESP32 tidak valid.")
    path = parsed.path.rstrip("/")
    for suffix in ("/capture", "/status", "/led", "/stream"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def resolve_esp32_stream_or_capture_url(raw_url: str) -> tuple[str, bool]:
    """Mengembalikan (url_target, is_mjpeg_stream) sesuai alamat yang diberikan pengguna."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise ValueError("Alamat IP/URL ESP32 belum diisi pada pengaturan.")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Format IP/URL ESP32 tidak valid.")
    path = parsed.path or ""
    if path in ("", "/"):
        path = "/capture"
    is_mjpeg = path.rstrip("/").endswith("/stream")
    final_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))
    return final_url, is_mjpeg


def generate_timestamp_filename(folder: Path, prefix: str = "img", ext: str = ".jpg") -> Path:
    """Membuat nama file unik berbasis tanggal & jam (YYYYMMDD_HHMMSS_mmm) agar tidak menimpa."""
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    stem = f"{prefix}_{now.strftime('%Y%m%d_%H%M%S')}_{now.microsecond // 1000:03d}"
    candidate = folder / f"{stem}{ext}"
    counter = 1
    while candidate.exists():
        candidate = folder / f"{stem}_{counter}{ext}"
        counter += 1
    return candidate


def save_rgb_frame(frame_rgb: np.ndarray, folder: Path, prefix: str) -> Path:
    """Menyimpan frame RGB uint8 ke file JPEG secara aman di Windows."""
    target = generate_timestamp_filename(folder, prefix=prefix, ext=".jpg")
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Gagal mengenkode frame ke format JPEG.")
    target.write_bytes(encoded.tobytes())
    return target


# ===========================================================================
# 3. PEKERJA KAMERA LOKAL / CAMO (THREAD TERPISAH + AUTO-RECONNECT)
# ===========================================================================

class LocalCameraWorker:
    """Thread pembaca live view untuk kamera lokal/virtual (Camo sebagai default)."""

    def __init__(
        self,
        capture_factory: Callable[[int, int], Any] | None = None,
        reconnect_delay: float = 2.0,
    ) -> None:
        self._capture_factory = capture_factory or (lambda idx, backend: cv2.VideoCapture(idx, backend))
        self._reconnect_delay = reconnect_delay
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._config_changed = threading.Event()

        self._device: CameraDevice | None = None
        self._enabled: bool = False
        self._latest_frame: np.ndarray | None = None
        self._last_frame_time: float | None = None
        self._last_frame_mono: float | None = None
        self._status: str = "Nonaktif"
        self._error_message: str = ""
        self._frame_count: int = 0
        self._fps: float = 0.0

        self._thread = threading.Thread(target=self._run, name="CamoWorkerThread", daemon=True)
        self._thread.start()

    def configure(self, device: CameraDevice | None, enabled: bool = True) -> None:
        """Mengganti sumber kamera atau mengaktifkan/menonaktifkan live view."""
        with self._lock:
            changed = (
                self._device != device
                or self._enabled != enabled
            )
            self._device = device
            self._enabled = enabled
            if not enabled:
                self._status = "Nonaktif"
                self._error_message = ""
                self._latest_frame = None
            elif device is None:
                self._status = "Perangkat tidak dipilih"
                self._error_message = "Tidak ada kamera terpilih dari daftar deteksi."
                self._latest_frame = None
            elif changed:
                self._status = f"Menghubungkan ke {device.name}..."
                self._error_message = ""
                self._latest_frame = None
        if changed:
            self._config_changed.set()

    def get_selected_device(self) -> CameraDevice | None:
        with self._lock:
            return self._device

    def wait_for_frame(self, timeout: float = 3.0) -> np.ndarray | None:
        """Menunggu hingga frame pertama tersedia saat kamera baru dibuka."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snap = self.get_snapshot()
            if snap["frame"] is not None:
                return snap["frame"]
            time.sleep(0.1)
        return self.get_snapshot()["frame"]

    def get_snapshot(self) -> dict[str, Any]:
        """Mengambil salinan status koneksi dan frame RGB terbaru secara thread-safe."""
        with self._lock:
            frame_copy = self._latest_frame.copy() if self._latest_frame is not None else None
            return {
                "device": self._device,
                "enabled": self._enabled,
                "frame": frame_copy,
                "last_frame_time": self._last_frame_time,
                "last_frame_mono": self._last_frame_mono,
                "status": self._status,
                "error_message": self._error_message,
                "frame_count": self._frame_count,
                "fps": self._fps,
                "connected": self._status == "Terhubung",
            }

    def stop(self) -> None:
        self._stop_event.set()
        self._config_changed.set()

    def _run(self) -> None:
        cap = None
        active_device: CameraDevice | None = None
        consecutive_failures = 0
        warmup_skips = 0
        fps_t0 = time.monotonic()
        fps_frames = 0

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    target_device = self._device
                    enabled = self._enabled

                if not enabled or target_device is None:
                    if cap is not None:
                        cap.release()
                        cap = None
                        active_device = None
                    self._config_changed.wait(timeout=0.3)
                    self._config_changed.clear()
                    continue

                if self._config_changed.is_set() or active_device != target_device:
                    self._config_changed.clear()
                    if cap is not None:
                        cap.release()
                        cap = None
                    active_device = target_device
                    consecutive_failures = 0
                    warmup_skips = 0

                # Buka kamera jika belum terbuka
                if cap is None:
                    try:
                        with self._lock:
                            self._status = f"Menghubungkan ke {active_device.name}..."
                        cap = self._capture_factory(active_device.index, active_device.backend)
                        if cap is None or not cap.isOpened():
                            if cap is not None:
                                cap.release()
                                cap = None
                            with self._lock:
                                self._status = "Terputus — mencoba sambung ulang..."
                                self._error_message = (
                                    f"Tidak dapat membuka {active_device.name} (index {active_device.index}). "
                                    "Pastikan aplikasi Camo / kamera aktif dan tidak dipakai aplikasi lain."
                                )
                            self._stop_event.wait(self._reconnect_delay)
                            continue
                    except Exception as exc:
                        if cap is not None:
                            cap.release()
                            cap = None
                        with self._lock:
                            self._status = "Terputus — mencoba sambung ulang..."
                            self._error_message = f"Gagal inisialisasi kamera: {exc}"
                        self._stop_event.wait(self._reconnect_delay)
                        continue

                # Baca frame terbaru
                try:
                    ret, bgr = cap.read()
                except Exception as exc:
                    ret, bgr = False, None
                    with self._lock:
                        self._error_message = f"Kesalahan pembacaan frame: {exc}"

                if not ret or bgr is None or bgr.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures >= 5:
                        cap.release()
                        cap = None
                        consecutive_failures = 0
                        with self._lock:
                            self._status = "Terputus — mencoba sambung ulang..."
                            if not self._error_message:
                                self._error_message = f"Sinyal video dari {active_device.name} terhenti."
                        self._stop_event.wait(self._reconnect_delay)
                    else:
                        self._stop_event.wait(0.05)
                    continue

                consecutive_failures = 0
                # Virtual camera seperti Camo sering mengirim 1-5 frame hitam/datar saat inisialisasi
                if warmup_skips < 20 and float(bgr.std()) < 1.5:
                    warmup_skips += 1
                    self._stop_event.wait(0.05)
                    continue
                warmup_skips = 20

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                now_wall = time.time()
                now_mono = time.monotonic()
                fps_frames += 1
                elapsed = now_mono - fps_t0
                if elapsed >= 1.0:
                    current_fps = fps_frames / elapsed
                    fps_t0 = now_mono
                    fps_frames = 0
                else:
                    current_fps = None

                with self._lock:
                    self._latest_frame = rgb
                    self._last_frame_time = now_wall
                    self._last_frame_mono = now_mono
                    self._status = "Terhubung"
                    self._error_message = ""
                    self._frame_count += 1
                    if current_fps is not None:
                        self._fps = current_fps

                self._stop_event.wait(0.03)
        finally:
            if cap is not None:
                cap.release()


# ===========================================================================
# 4. PEKERJA ESP32-CAM WI-FI (THREAD TERPISAH + AUTO-RECONNECT)
# ===========================================================================

def _decode_jpeg_bytes_to_rgb(img_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class Esp32StreamWorker:
    """Thread pembaca live view ESP32-CAM melalui jaringan Wi-Fi (/capture atau /stream)."""

    def __init__(
        self,
        urlopen_fn: Callable[..., Any] | None = None,
        reconnect_delay: float = 2.0,
        request_timeout: float = 3.5,
    ) -> None:
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self._reconnect_delay = reconnect_delay
        self._request_timeout = request_timeout
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._config_changed = threading.Event()

        self._raw_url: str = ""
        self._enabled: bool = False
        self._latest_frame: np.ndarray | None = None
        self._last_frame_time: float | None = None
        self._last_frame_mono: float | None = None
        self._status: str = "Nonaktif"
        self._error_message: str = ""
        self._frame_count: int = 0
        self._fps: float = 0.0

        self._thread = threading.Thread(target=self._run, name="Esp32WorkerThread", daemon=True)
        self._thread.start()

    def configure(self, raw_url: str, enabled: bool = True) -> None:
        """Mengatur alamat IP/URL ESP32 dari pengaturan UI tanpa hardcode."""
        cleaned = (raw_url or "").strip()
        with self._lock:
            changed = (self._raw_url != cleaned) or (self._enabled != enabled)
            self._raw_url = cleaned
            self._enabled = enabled
            if not enabled:
                self._status = "Nonaktif"
                self._error_message = ""
                self._latest_frame = None
            elif not cleaned:
                self._status = "Alamat IP belum diisi"
                self._error_message = "Masukkan IP/URL ESP32-CAM di pengaturan untuk memulai live view."
                self._latest_frame = None
            elif changed:
                self._status = f"Menghubungkan ke {cleaned}..."
                self._error_message = ""
                self._latest_frame = None
        if changed:
            self._config_changed.set()

    def get_selected_device(self) -> CameraDevice | None:
        with self._lock:
            return self._device

    def wait_for_frame(self, timeout: float = 3.0) -> np.ndarray | None:
        """Menunggu hingga frame pertama tersedia saat kamera baru dibuka."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snap = self.get_snapshot()
            if snap["frame"] is not None:
                return snap["frame"]
            time.sleep(0.1)
        return self.get_snapshot()["frame"]

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            frame_copy = self._latest_frame.copy() if self._latest_frame is not None else None
            return {
                "url": self._raw_url,
                "enabled": self._enabled,
                "frame": frame_copy,
                "last_frame_time": self._last_frame_time,
                "last_frame_mono": self._last_frame_mono,
                "status": self._status,
                "error_message": self._error_message,
                "frame_count": self._frame_count,
                "fps": self._fps,
                "connected": self._status == "Terhubung",
            }

    def stop(self) -> None:
        self._stop_event.set()
        self._config_changed.set()

    def _update_frame(self, rgb: np.ndarray, fps_state: list[float]) -> None:
        now_wall = time.time()
        now_mono = time.monotonic()
        fps_state[1] += 1
        elapsed = now_mono - fps_state[0]
        if elapsed >= 1.0:
            current_fps = fps_state[1] / elapsed
            fps_state[0] = now_mono
            fps_state[1] = 0
        else:
            current_fps = None

        with self._lock:
            self._latest_frame = rgb
            self._last_frame_time = now_wall
            self._last_frame_mono = now_mono
            self._status = "Terhubung"
            self._error_message = ""
            self._frame_count += 1
            if current_fps is not None:
                self._fps = current_fps

    def _run(self) -> None:
        fps_state = [time.monotonic(), 0.0]

        while not self._stop_event.is_set():
            with self._lock:
                raw_url = self._raw_url
                enabled = self._enabled

            if not enabled or not raw_url:
                self._config_changed.wait(timeout=0.3)
                self._config_changed.clear()
                continue

            self._config_changed.clear()
            try:
                target_url, is_mjpeg = resolve_esp32_stream_or_capture_url(raw_url)
            except ValueError as exc:
                with self._lock:
                    self._status = "URL tidak valid"
                    self._error_message = str(exc)
                self._config_changed.wait(timeout=0.5)
                continue

            try:
                req = urllib.request.Request(
                    target_url,
                    headers={"User-Agent": "Streamlit-ShoeSense-Live/1.0"},
                )
                with self._urlopen(req, timeout=self._request_timeout) as resp:
                    content_type = (resp.headers.get("Content-Type") or "").lower()
                    if is_mjpeg or "multipart/x-mixed-replace" in content_type:
                        self._read_mjpeg_loop(resp, raw_url, fps_state)
                    else:
                        data = resp.read(10 * 1024 * 1024)
                        rgb = _decode_jpeg_bytes_to_rgb(data)
                        if rgb is None:
                            raise ValueError("Data dari ESP32 bukan gambar JPEG valid.")
                        self._update_frame(rgb, fps_state)
                        self._stop_event.wait(0.08)
            except Exception as exc:
                with self._lock:
                    if self._raw_url == raw_url and self._enabled:
                        self._status = "Terputus — mencoba sambung ulang..."
                        self._error_message = f"Koneksi ESP32 ({target_url}) terputus: {exc}"
                self._stop_event.wait(self._reconnect_delay)

    def _read_mjpeg_loop(self, resp: Any, expected_url: str, fps_state: list[float]) -> None:
        buf = bytearray()
        while not self._stop_event.is_set() and not self._config_changed.is_set():
            with self._lock:
                if not self._enabled or self._raw_url != expected_url:
                    return
            chunk = resp.read(8192)
            if not chunk:
                raise ConnectionError("Stream MJPEG ESP32 berakhir.")
            buf.extend(chunk)
            if len(buf) > 4 * 1024 * 1024:
                buf = buf[-512 * 1024 :]

            while True:
                start = buf.find(b"\xff\xd8")
                if start == -1:
                    break
                end = buf.find(b"\xff\xd9", start + 2)
                if end == -1:
                    break
                jpeg_bytes = bytes(buf[start : end + 2])
                del buf[: end + 2]
                rgb = _decode_jpeg_bytes_to_rgb(jpeg_bytes)
                if rgb is not None:
                    self._update_frame(rgb, fps_state)


# ===========================================================================
# 5. PENJADWAL PENGAMBILAN GAMBAR OTOMATIS & HUB DUAL KAMERA
# ===========================================================================

class DualCameraHub:
    """Koordinator terpusat untuk live view Camo + ESP32-CAM dan auto-capture."""

    def __init__(
        self,
        camo_dir: Path = CAPTURES_CAMO_DIR,
        esp32_dir: Path = CAPTURES_ESP32_DIR,
        camo_worker: LocalCameraWorker | None = None,
        esp32_worker: Esp32StreamWorker | None = None,
    ) -> None:
        self.camo_dir = camo_dir
        self.esp32_dir = esp32_dir
        self.camo_dir.mkdir(parents=True, exist_ok=True)
        self.esp32_dir.mkdir(parents=True, exist_ok=True)

        self.camo_worker = camo_worker or LocalCameraWorker()
        self.esp32_worker = esp32_worker or Esp32StreamWorker()

        self._sched_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._auto_running: bool = False
        self._interval_seconds: int = 15
        self._capture_camo: bool = True
        self._capture_esp32: bool = True

        self._last_tick_mono: float | None = None
        self._next_tick_mono: float | None = None
        self._camo_saved_count: int = 0
        self._esp32_saved_count: int = 0
        self._last_camo_file: str | None = None
        self._last_esp32_file: str | None = None
        self._last_capture_note: str = ""
        self._pending_predictions: list[dict[str, Any]] = []

        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop,
            name="AutoCaptureScheduler",
            daemon=True,
        )
        self._scheduler_thread.start()

    def start_auto_capture(self, interval_seconds: int, capture_camo: bool = True, capture_esp32: bool = True) -> None:
        """Memulai pengambilan gambar otomatis dan langsung menjadwalkan siklus pertama."""
        interval = max(1, int(interval_seconds))
        now = time.monotonic()
        with self._sched_lock:
            self._interval_seconds = interval
            self._capture_camo = capture_camo
            self._capture_esp32 = capture_esp32
            self._auto_running = True
            self._last_tick_mono = None
            self._next_tick_mono = now  # Ambil frame pertama segera saat Mulai ditekan

    def stop_auto_capture(self) -> None:
        """Menghentikan pengambilan gambar otomatis."""
        with self._sched_lock:
            self._auto_running = False
            self._next_tick_mono = None

    def set_interval(self, interval_seconds: int) -> None:
        """Mengubah interval detik; jika sedang berjalan, jadwal berikutnya langsung menyesuaikan."""
        interval = max(1, int(interval_seconds))
        now = time.monotonic()
        with self._sched_lock:
            if self._interval_seconds == interval:
                return
            self._interval_seconds = interval
            if self._auto_running:
                if self._last_tick_mono is not None:
                    self._next_tick_mono = max(now, self._last_tick_mono + interval)
                else:
                    self._next_tick_mono = now + interval

    def set_capture_targets(self, capture_camo: bool, capture_esp32: bool) -> None:
        with self._sched_lock:
            self._capture_camo = capture_camo
            self._capture_esp32 = capture_esp32

    def capture_once(self, target: str = "both", is_auto: bool = False) -> dict[str, Any]:
        """Mengambil dan menyimpan frame terbaru (target: 'camo', 'esp32', atau 'both')."""
        saved: dict[str, Any] = {"camo": None, "esp32": None, "errors": []}
        now_mono = time.monotonic()

        if target in ("camo", "both"):
            snap = self.camo_worker.get_snapshot()
            frame = snap["frame"]
            fresh = snap["last_frame_mono"] is not None and (now_mono - snap["last_frame_mono"] <= 10.0)
            if frame is not None and (not is_auto or fresh):
                try:
                    path = save_rgb_frame(frame, self.camo_dir, prefix="camo")
                    saved["camo"] = str(path)
                    with self._sched_lock:
                        self._camo_saved_count += 1
                        self._last_camo_file = path.name
                        if is_auto:
                            self._pending_predictions.append(
                                {"source": "camo", "frame": frame.copy(), "file_name": path.name}
                            )
                except Exception as exc:
                    saved["errors"].append(f"Camo: {exc}")
            elif not is_auto:
                saved["errors"].append("Camo belum memiliki frame aktif untuk disimpan.")

        if target in ("esp32", "both"):
            snap = self.esp32_worker.get_snapshot()
            frame = snap["frame"]
            fresh = snap["last_frame_mono"] is not None and (now_mono - snap["last_frame_mono"] <= 10.0)
            if frame is not None and (not is_auto or fresh):
                try:
                    path = save_rgb_frame(frame, self.esp32_dir, prefix="esp32")
                    saved["esp32"] = str(path)
                    with self._sched_lock:
                        self._esp32_saved_count += 1
                        self._last_esp32_file = path.name
                        if is_auto:
                            self._pending_predictions.append(
                                {"source": "esp32", "frame": frame.copy(), "file_name": path.name}
                            )
                except Exception as exc:
                    saved["errors"].append(f"ESP32: {exc}")
            elif not is_auto:
                saved["errors"].append("ESP32-CAM belum memiliki frame aktif untuk disimpan.")

        return saved

    def pop_pending_predictions(self) -> list[dict[str, Any]]:
        """Mengambil dan mengosongkan antrean frame baru yang siap diprediksi oleh UI."""
        with self._sched_lock:
            if not self._pending_predictions:
                return []
            items = list(self._pending_predictions)
            self._pending_predictions.clear()
            return items

    def get_scheduler_state(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._sched_lock:
            countdown = (
                max(0.0, self._next_tick_mono - now)
                if self._auto_running and self._next_tick_mono is not None
                else None
            )
            return {
                "auto_running": self._auto_running,
                "interval_seconds": self._interval_seconds,
                "capture_camo": self._capture_camo,
                "capture_esp32": self._capture_esp32,
                "countdown": countdown,
                "camo_saved_count": self._camo_saved_count,
                "esp32_saved_count": self._esp32_saved_count,
                "last_camo_file": self._last_camo_file,
                "last_esp32_file": self._last_esp32_file,
                "last_capture_note": self._last_capture_note,
            }

    def _scheduler_loop(self) -> None:
        while not self._stop_event.is_set():
            should_trigger = False
            cap_camo = False
            cap_esp32 = False
            now = time.monotonic()

            with self._sched_lock:
                if self._auto_running and self._next_tick_mono is not None and now >= self._next_tick_mono:
                    should_trigger = True
                    cap_camo = self._capture_camo
                    cap_esp32 = self._capture_esp32
                    self._last_tick_mono = now
                    self._next_tick_mono = now + self._interval_seconds

            if should_trigger:
                if cap_camo and cap_esp32:
                    target = "both"
                elif cap_camo:
                    target = "camo"
                elif cap_esp32:
                    target = "esp32"
                else:
                    target = "none"

                if target != "none":
                    res = self.capture_once(target=target, is_auto=True)
                    parts = []
                    if res["camo"]:
                        parts.append(f"Camo: {Path(res['camo']).name}")
                    if res["esp32"]:
                        parts.append(f"ESP32: {Path(res['esp32']).name}")
                    if parts:
                        with self._sched_lock:
                            self._last_capture_note = "Tersimpan otomatis (" + " | ".join(parts) + ")"

            self._stop_event.wait(0.05)

    def stop(self) -> None:
        self._stop_event.set()
        self.camo_worker.stop()
        self.esp32_worker.stop()


def default_esp32_url_from_env() -> str:
    """Membaca alamat IP/URL ESP32 opsional dari environment variable (tidak ditanam di kode)."""
    return os.environ.get("ESP32_CAM_URL", "").strip()
