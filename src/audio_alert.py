"""
src/audio_alert.py
Modul pemutar audio notifikasi (`notifikasi.mpeg`) 1 kali per deteksi 'Tidak Rapi'.

Tidak me-loop suara terus-menerus: setiap 1 prediksi 'Tidak Rapi' memicu
1 kali pemutaran `notifikasi.mpeg` (~3,08 detik), lalu diam hingga masa
pengujian/prediksi berikutnya.
"""

from __future__ import annotations

import base64
import io
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np

if sys.platform.startswith("win"):
    import winsound
else:  # pragma: no cover
    winsound = None  # type: ignore[assignment]


ROOT_DIR = Path(__file__).resolve().parent.parent
NOTIF_AUDIO_PATH = ROOT_DIR / "notifikasi.mpeg"
CACHED_WAV_PATH = Path(tempfile.gettempdir()) / "shoetidiness_notifikasi.wav"


def is_running_in_container() -> bool:
    """Mendeteksi apakah aplikasi berjalan di dalam container Docker Linux."""
    return Path("/.dockerenv").exists() or not sys.platform.startswith("win")


def load_notification_base64(audio_path: Path = NOTIF_AUDIO_PATH) -> str | None:
    """Membaca file `notifikasi.mpeg` sebagai string Base64 untuk tag HTML5 <audio>."""
    if not audio_path.exists():
        return None
    return base64.b64encode(audio_path.read_bytes()).decode("ascii")


def ensure_decoded_wav(
    audio_path: Path = NOTIF_AUDIO_PATH,
    wav_path: Path = CACHED_WAV_PATH,
) -> tuple[Path | None, float]:
    """Mendekode `notifikasi.mpeg` menjadi file WAV PCM standar untuk `winsound`."""
    if not audio_path.exists():
        return None, 3.1

    try:
        import av  # type: ignore
    except ImportError:
        return None, 3.1

    try:
        if wav_path.exists() and wav_path.stat().st_mtime >= audio_path.stat().st_mtime:
            with wave.open(str(wav_path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 22050
                return wav_path, float(frames) / float(rate)

        chunks: list[np.ndarray] = []
        sample_rate = 22050
        with av.open(str(audio_path)) as container:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))

        if not chunks:
            return None, 3.1

        pcm = np.concatenate(chunks).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())

        wav_path.write_bytes(buf.getvalue())
        duration_sec = float(len(pcm)) / float(sample_rate)
        return wav_path, max(duration_sec, 0.5)
    except Exception:
        return None, 3.1


class LocalAudioAlarmWorker:
    """Pengelola pemutaran `notifikasi.mpeg` 1 kali per event deteksi Tidak Rapi."""

    def __init__(
        self,
        audio_path: Path = NOTIF_AUDIO_PATH,
        play_fn: Any = None,
    ) -> None:
        self.audio_path = audio_path
        self._lock = threading.Lock()
        self._play_count: int = 0
        self._last_error: str = ""
        self._wav_path, self._duration_sec = ensure_decoded_wav(audio_path)

        if play_fn is not None:
            self._play_fn = play_fn
        elif winsound is not None:
            self._play_fn = self._default_winsound_play
        else:
            self._play_fn = None

    def _default_winsound_play(self, start: bool) -> None:
        if winsound is None:
            return
        if not start:
            winsound.PlaySound(None, winsound.SND_PURGE)
            return
        if self._wav_path is not None and self._wav_path.exists():
            winsound.PlaySound(str(self._wav_path), winsound.SND_FILENAME | winsound.SND_ASYNC)

    def can_play_local(self) -> bool:
        return self._play_fn is not None and self._wav_path is not None and self._wav_path.exists()

    def trigger_once(self) -> tuple[bool, str]:
        """Memutar `notifikasi.mpeg` tepat 1 kali (tanpa loop)."""
        if not self.audio_path.exists():
            return False, f"File `{self.audio_path.name}` tidak ditemukan."
        if not self.can_play_local() and self._play_fn is None:
            return False, "Pemutar speaker lokal hanya tersedia di Windows dengan PyAV."
        try:
            self._play_fn(True)
            with self._lock:
                self._play_count += 1
                self._last_error = ""
            return True, f"Memutar `{self.audio_path.name}` (1x)."
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            return False, f"Gagal memutar audio: {exc}"

    def stop_playback(self) -> None:
        """Menghentikan pemutaran audio yang sedang berjalan (jika ada)."""
        if self._play_fn is not None:
            try:
                self._play_fn(False)
            except Exception:
                pass

    def play_once_test(self) -> tuple[bool, str]:
        """Alias pengujian pemutaran 1 kali."""
        return self.trigger_once()

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "play_count": self._play_count,
                "duration_sec": self._duration_sec,
                "wav_ready": self.can_play_local(),
                "audio_exists": self.audio_path.exists(),
                "last_error": self._last_error,
            }
