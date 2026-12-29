"""Бесшовная цензура матов: вырезает только голос стримера (GTCRN + STFT Wiener), сохраняя звуки игры и музыку."""
import math
import os
import sys
import threading
import urllib.request
from typing import Callable, Optional

import numpy as np
from scipy.signal import istft, resample_poly, stft

from . import config as _cfg

VOICE_MODEL_DIR = os.path.join(_cfg.ROOT_DIR, "cache", "voice_censor")
GTCRN_FILENAME = "gtcrn_simple.onnx"
GTCRN_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"


def _import_sherpa():
    try:
        import sherpa_onnx
        return sherpa_onnx
    except ImportError:
        venv_sp = os.path.join(_cfg.ROOT_DIR, ".venv", "Lib", "site-packages")
        if os.path.isdir(venv_sp) and venv_sp not in sys.path:
            sys.path.append(venv_sp)
            try:
                import sherpa_onnx
                return sherpa_onnx
            except ImportError:
                pass
    return None


def seamless_censor_runtime_available() -> bool:
    """True, если sherpa-onnx доступен для выделения голоса GTCRN."""
    m = _import_sherpa()
    return m is not None and hasattr(m, "OfflineSpeechDenoiser")


def gtcrn_model_ready() -> bool:
    p = os.path.join(VOICE_MODEL_DIR, GTCRN_FILENAME)
    return os.path.exists(p) and os.path.getsize(p) > 100_000


def ensure_gtcrn_model(log: Optional[Callable[[str], None]] = None) -> str:
    os.makedirs(VOICE_MODEL_DIR, exist_ok=True)
    dst = os.path.join(VOICE_MODEL_DIR, GTCRN_FILENAME)
    if os.path.exists(dst) and os.path.getsize(dst) > 100_000:
        return dst
    if log:
        log("[ЦЕНЗОР/GTCRN] Скачиваю модель выделения голоса gtcrn_simple.onnx (0.5 МБ)...")
    req = urllib.request.Request(GTCRN_URL, headers={"User-Agent": "Dota2Studio/1.0"})
    tmp = dst + ".dl.tmp"
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dst)
    if log:
        log("[ЦЕНЗОР/GTCRN] Модель готова.")
    return dst


_DENOISER = None
_DENOISER_LOCK = threading.Lock()


def get_gtcrn_denoiser(log: Optional[Callable[[str], None]] = None):
    """Загружает OfflineSpeechDenoiser (GTCRN) один раз на процесс."""
    global _DENOISER
    if _DENOISER is None:
        with _DENOISER_LOCK:
            if _DENOISER is None:
                sherpa = _import_sherpa()
                if sherpa is None:
                    raise RuntimeError("sherpa-onnx не установлен")
                model_path = ensure_gtcrn_model(log=log)
                cfg = sherpa.OfflineSpeechDenoiserConfig(
                    model=sherpa.OfflineSpeechDenoiserModelConfig(
                        gtcrn=sherpa.OfflineSpeechDenoiserGtcrnModelConfig(model=model_path),
                        num_threads=2,
                        provider="cpu",
                    )
                )
                _DENOISER = sherpa.OfflineSpeechDenoiser(cfg)
    return _DENOISER


def _speech_mask_16k(denoiser, mono_f32: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Оценивает частотно-временную маску голоса (0..1) на 16 кГц через GTCRN."""
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        x16 = resample_poly(mono_f32, 16000 // g, int(sr) // g).astype(np.float32)
    else:
        x16 = np.ascontiguousarray(mono_f32, dtype=np.float32)

    out = denoiser(x16, 16000)
    v16 = np.asarray(out.samples, dtype=np.float32)
    n = min(len(x16), len(v16))
    if n < 256:
        return np.zeros(1), np.zeros(1), np.ones((1, 1), dtype=np.float32)
    x16 = x16[:n]
    v16 = v16[:n]

    f16, t16, Zx = stft(x16, fs=16000, nperseg=512, noverlap=384)
    _, _, Zv = stft(v16, fs=16000, nperseg=512, noverlap=384)

    px = np.abs(Zx) ** 2
    pv = np.abs(Zv) ** 2
    # Доля речи в каждой частотно-временной ячейке (с мягким сглаживанием, без артефактов фазы)
    speech_ratio = np.clip(pv / (px + 1e-8), 0.0, 1.0)
    # Дополнительно усиливаем подавление в голосовой полосе 120–4500 Гц, чтобы мат не просачивался
    voice_band = (f16 >= 110.0) & (f16 <= 5500.0)
    speech_prob = speech_ratio.copy()
    speech_prob[voice_band] = np.clip(speech_prob[voice_band] * 1.45, 0.0, 1.0)
    keep_mask = np.clip((1.0 - speech_prob) ** 2.2, 0.0, 1.0).astype(np.float32)
    return f16, t16, keep_mask


def remove_voice_in_span(
    audio_data: np.ndarray,
    rate: int,
    s_idx: int,
    e_idx: int,
    denoiser,
    pad_sec: float = 0.45,
    fade_sec: float = 0.015,
) -> bool:
    """Бесшовно подавляет голос на отрезке [s_idx, e_idx] прямо в буфере audio_data (int16/float),
    сохраняя звуки игры и музыку. Возвращает True при успехе."""
    total = len(audio_data)
    if e_idx <= s_idx + 8 or denoiser is None:
        return False

    pad = int(pad_sec * rate)
    w0 = max(0, s_idx - pad)
    w1 = min(total, e_idx + pad)
    seg_raw = audio_data[w0:w1]
    if len(seg_raw) < 512:
        return False

    is_int = np.issubdtype(audio_data.dtype, np.integer)
    scale = float(max(1, abs(np.iinfo(audio_data.dtype).min))) if is_int else 1.0
    seg_f = seg_raw.astype(np.float32) / scale

    is_stereo = seg_f.ndim == 2
    mono_f = seg_f.mean(axis=1) if is_stereo else seg_f

    f16, t16, keep16 = _speech_mask_16k(denoiser, mono_f, rate)
    if keep16.shape[0] < 4 or keep16.shape[1] < 2:
        return False

    # Строим 44.1/48 кГц маску на базе частотно-временной сетки исходного сигнала
    nperseg = 1024 if rate >= 32000 else 512
    noverlap = (nperseg * 3) // 4
    channels = [seg_f[:, ch] for ch in range(seg_f.shape[1])] if is_stereo else [seg_f]
    cleaned_chs = []

    f_hi, t_hi, Z0 = stft(channels[0], fs=rate, nperseg=nperseg, noverlap=noverlap)
    # Интерполируем маску по частоте и времени на сетку исходного сигнала
    # Для частот выше 7.5 кГц привязываем подавление к свистящим (4–7.5 кГц), чтобы «с/ш/ф» мата не пробивались
    sib_mask_t = keep16[(f16 >= 3800.0) & (f16 <= 7600.0), :].mean(axis=0)
    keep_f = np.empty((len(f_hi), len(t16)), dtype=np.float32)
    for ti in range(len(t16)):
        keep_f[:, ti] = np.interp(f_hi, f16, keep16[:, ti], left=1.0, right=float(sib_mask_t[ti]))
    keep_hi = np.empty((len(f_hi), len(t_hi)), dtype=np.float32)
    for fi in range(len(f_hi)):
        keep_hi[fi, :] = np.interp(t_hi, t16, keep_f[fi, :])

    # В речевой полосе (95–6800 Гц — от мужского основного тона до свистящих) жёстко гасим разборчивость речи,
    # а суб-бас (<95 Гц: взрывы, бас музыки) и воздух (>6800 Гц) оставляем по маске GTCRN —
    # мат исчезает на 100%, но нет резкого «провала в тишину»!
    speech_core = (f_hi >= 95.0) & (f_hi <= 6800.0)
    keep_hi[speech_core, :] = np.minimum(keep_hi[speech_core, :] * 0.03, 0.025)
    low_body = f_hi < 95.0
    keep_hi[low_body, :] = np.clip(keep_hi[low_body, :], 0.40, 1.0)

    for ci, ch_sig in enumerate(channels):
        Z = Z0 if ci == 0 else stft(ch_sig, fs=rate, nperseg=nperseg, noverlap=noverlap)[2]
        _, rec = istft(Z * keep_hi, fs=rate, nperseg=nperseg, noverlap=noverlap)
        rec = rec[: len(ch_sig)]
        if len(rec) < len(ch_sig):
            rec = np.pad(rec, (0, len(ch_sig) - len(rec)))
        cleaned_chs.append(rec)

    bg_f = np.stack(cleaned_chs, axis=1) if is_stereo else cleaned_chs[0]

    # Смешиваем очищенный фон только внутри [s_idx, e_idx] с плавным 15 мс кроссфейдом
    rel_s = s_idx - w0
    rel_e = e_idx - w0
    span = rel_e - rel_s
    fade = min(int(fade_sec * rate), span // 3)
    blend = np.ones(span, dtype=np.float32)
    if fade > 0:
        blend[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        blend[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

    orig_span = seg_f[rel_s:rel_e]
    bg_span = bg_f[rel_s:rel_e]
    if is_stereo:
        mixed = orig_span * (1.0 - blend[:, None]) + bg_span * blend[:, None]
    else:
        mixed = orig_span * (1.0 - blend) + bg_span * blend

    if is_int:
        info = np.iinfo(audio_data.dtype)
        audio_data[s_idx:e_idx] = np.clip(np.round(mixed * scale), info.min, info.max).astype(audio_data.dtype)
    else:
        audio_data[s_idx:e_idx] = mixed.astype(audio_data.dtype)
    return True
