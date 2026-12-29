"""Распознавание речи (TinyASR / Whisper), Silero VAD, словарь матов и подтяжка границ речи."""
import math
import os
import re
import subprocess
import threading
import time
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from studio import config as _cfg
from studio.config import (
    SAFE_WORDS,
    WHISPER_AVAILABLE,
    WHISPER_MODEL_NAME,
    _cache_key,
    _cache_load,
    _cache_save,
    get_asr_model_tag,
)
if WHISPER_AVAILABLE:
    from faster_whisper import WhisperModel
from studio.ffmpeg_ops import (
    CancelledError,
    _run_tracked,
    check_cancelled,
    find_ffmpeg,
)
from studio.tinyasr_engine import (
    get_tinyasr_engine,
    tinyasr_assets_ready,
    tinyasr_runtime_available,
    words_to_segments,
)


def asr_available():
    """True, если доступен хотя бы один движок распознавания речи (TinyASR или Whisper)."""
    return bool(WHISPER_AVAILABLE or tinyasr_runtime_available())


def active_asr_engine():
    """Возвращает фактически используемый движок ('tinyasr' или 'whisper') с безопасным откатом."""
    wanted = str(getattr(_cfg, "ASR_ENGINE", "tinyasr") or "tinyasr").strip().lower()
    if wanted == "tinyasr" and tinyasr_runtime_available():
        return "tinyasr"
    if WHISPER_AVAILABLE:
        return "whisper"
    if tinyasr_runtime_available():
        return "tinyasr"
    return "none"


def _load_wav_16k_mono(wav_path):
    """Читает WAV и приводит к float32 16 кГц моно (в памяти, без вызова ffmpeg)."""
    sr, data = wavfile.read(wav_path)
    if data.ndim == 2:
        pcm = data.mean(axis=1, dtype=np.float32)
    else:
        pcm = data.astype(np.float32)
    if np.issubdtype(data.dtype, np.integer):
        pcm = pcm / float(max(1, abs(np.iinfo(data.dtype).min)))
    if sr != 16000 and len(pcm) > 0:
        g = math.gcd(int(sr), 16000)
        pcm = resample_poly(pcm, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def transcribe_words_wav(wav_path, log=None):
    """Унифицированная расшифровка WAV с пословными таймкодами: [(слово, start_s, end_s), ...]."""
    eng = active_asr_engine()
    if eng == "tinyasr":
        try:
            if log:
                log("[ASR] Движок: TinyASR (en-ru-uk, CPU INT4)...")
            pcm = _load_wav_16k_mono(wav_path)
            raw_words = get_tinyasr_engine(log=log).transcribe_pcm(pcm, lang="ru", beam=4, log=log)
            return [(w["text"], float(w["start"]), float(w["end"])) for w in raw_words if w.get("text")]
        except CancelledError:
            raise
        except Exception as e:
            if log:
                log(f"[TINYASR] Ошибка ({e}) — откатываюсь на Whisper...")
            if not WHISPER_AVAILABLE:
                raise

    if not WHISPER_AVAILABLE:
        raise RuntimeError("Ни TinyASR, ни faster-whisper недоступны.")
    if log:
        log(f"[ASR] Движок: Whisper (модель: {WHISPER_MODEL_NAME})...")
    model = get_whisper_model()
    segments, _ = model.transcribe(wav_path, language="ru", word_timestamps=True, vad_filter=True, beam_size=1)
    words = []
    for seg in segments:
        check_cancelled()
        for w in (seg.words or []):
            txt = (w.word or "").strip()
            if txt:
                words.append((txt, float(w.start), float(w.end)))
    return words

def load_user_swears(file_path):
    if not file_path or not os.path.exists(file_path):
        return set()
    words = set()
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip().lower()
            if w and len(w) >= 2 and w not in SAFE_WORDS:
                words.add(w)
    return words

_SWEAR_ROOT_RE = re.compile(
    r"ху[йяеёию]|пизд|пид[оа]р|^бля|"
    r"(?:^|(?:за|на|по|вы|у|с|от|об|под|пере|раз|про|до|из|недо|в)[ъь]?)[её]б[аоуиёлнштс]"
)

def is_bad_word(word_str, swear_dict):
    clean = re.sub(r"[^\w]", "", word_str).lower().strip()
    if not clean or len(clean) < 2 or clean in SAFE_WORDS:
        return False
    if clean in swear_dict or _SWEAR_ROOT_RE.search(clean):
        return True
    # Совпадение по началу слова (от 4 букв): поиск в середине цепляет
    # «употреблять», «оскорблять», «колебать», «плохой», «требует»
    for bad in swear_dict:
        if len(bad) >= 4 and clean.startswith(bad):
            return True
    return False

def find_nearest_silence(target_t, phrases, min_t, max_t, search_radius=30.0, min_gap=0.4):
    """Ищет ближайшую паузу в речи к target_t в пределах ±search_radius.
    Если в target_t уже тишина — возвращает target_t. Если тишины нет — None."""
    if not any(a <= target_t <= b for a, b in phrases):
        return target_t
    lo = max(min_t, target_t - search_radius)
    hi = min(max_t, target_t + search_radius)
    # Собираем свободные интервалы (паузы) внутри [lo, hi]
    busy = sorted((max(lo, a), min(hi, b)) for a, b in phrases if b >= lo and a <= hi)
    merged = []
    for a, b in busy:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    gaps = []
    cur = lo
    for a, b in merged:
        if a - cur >= min_gap:
            gaps.append((cur, a))
        cur = max(cur, b)
    if hi - cur >= min_gap:
        gaps.append((cur, hi))
    if not gaps:
        return None
    best_t, best_dist = None, float("inf")
    for ga, gb in gaps:
        # ставим внутрь паузы с небольшим отступом от речи (0.15 с), чтобы не резать край слова
        pad = min(0.15, (gb - ga) * 0.25)
        cand = max(ga + pad, min(gb - pad, target_t))
        dist = abs(cand - target_t)
        if dist < best_dist:
            best_dist = dist
            best_t = cand
    return best_t

def build_speech_boundary_windows(segments, limit, back=18.0, fwd=45.0, inner=12.0):
    """Строит короткие окна только вокруг точек реза (начала и конца кусков),
    объединяя пересекающиеся, чтобы не расшифровывать середины длинных сцен."""
    raw = []
    for s, e in segments:
        if e - s <= inner * 2.0:
            raw.append((max(0.0, s - back), min(limit, e + fwd)))
        else:
            raw.append((max(0.0, s - back), min(limit, s + inner)))
            raw.append((max(0.0, e - inner), min(limit, e + fwd)))
    raw.sort()
    merged = []
    for a, b in raw:
        if b <= a:
            continue
        if merged and a <= merged[-1][1] + 2.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged

def detect_speech_intervals_vad(audio_16k_float, windows, logger=None):
    """Быстрый поиск фраз речи на границах склеек через встроенный Silero VAD (в 15-30x быстрее Whisper).
    Работает напрямую по уже загруженному в память массиву 16 кГц — без временных WAV и подпроцессов."""
    if not WHISPER_AVAILABLE or audio_16k_float is None or not len(audio_16k_float) or not windows:
        return None
    try:
        from faster_whisper.vad import get_speech_timestamps, VadOptions
    except Exception:
        return None

    sr = 16000
    n_samples = len(audio_16k_float)
    opts = VadOptions(threshold=0.45, min_speech_duration_ms=250, min_silence_duration_ms=900, speech_pad_ms=300)
    raw_spans = []
    t0 = time.time()
    try:
        for i, (w0, w1) in enumerate(windows):
            if i % 8 == 0:
                check_cancelled()
            s0 = max(0, int(w0 * sr))
            s1 = min(n_samples, int(w1 * sr))
            if s1 - s0 < sr // 2:
                continue
            chunk = audio_16k_float[s0:s1]
            stamps = get_speech_timestamps(chunk, vad_options=opts, sampling_rate=sr)
            for st in stamps:
                a = w0 + st["start"] / float(sr)
                b = w0 + st["end"] / float(sr)
                if b > a:
                    raw_spans.append((a, b))
    except CancelledError:
        raise
    except Exception as e:
        if logger:
            logger(f"[РЕЧЬ/VAD] Откат на Whisper ({e})")
        return None

    raw_spans.sort(key=lambda x: (x[0], x[1]))
    phrases = []
    for a, b in raw_spans:
        if phrases and a - phrases[-1][1] < 1.5:
            phrases[-1][1] = max(phrases[-1][1], b)
        else:
            phrases.append([a, b])
    if logger:
        logger(f"[РЕЧЬ/VAD] Границы речи найдены за {time.time() - t0:.1f}с ({len(phrases)} фраз в {len(windows)} окнах).")
    return [tuple(p) for p in phrases]

def transcribe_speech_intervals(video_path, windows, logger=None):
    """Фразы речи вокруг указанных моментов. windows: [(t0, t1)]. Возвращает [(начало, конец)] в секундах исходника."""
    if not asr_available() or not windows:
        return []

    ff = find_ffmpeg()
    tmp_wav = os.path.join(_cfg.TEMP_DIR, f"speech_{int(time.time()*1000)}.wav")
    all_words = []
    try:
        for i, (w0, w1) in enumerate(windows):
            check_cancelled()
            key = _cache_key(video_path, f"words|{float(w0):.2f}|{float(w1):.2f}")
            cached = _cache_load(key)
            if cached and "words" in cached:
                words = cached["words"]
            else:
                _run_tracked([ff, "-y", "-ss", f"{w0:.2f}", "-to", f"{w1:.2f}", "-i", video_path,
                              "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp_wav])
                if not os.path.exists(tmp_wav):
                    continue
                word_tuples = transcribe_words_wav(tmp_wav)
                words = [[w0 + st, w0 + en] for (_txt, st, en) in word_tuples]
                _cache_save(key, {"words": words})
                if os.path.exists(tmp_wav):
                    os.remove(tmp_wav)

            for a, b in words:
                if b > a:
                    all_words.append((float(a), float(b)))
            if logger and (i + 1) % 10 == 0:
                logger(f"[РЕЧЬ] Проверено склеек: {i+1}/{len(windows)}")
    except CancelledError:
        raise
    except Exception as e:
        if logger:
            logger(f"[РЕЧЬ] Ошибка распознавания: {e}")
    finally:
        if os.path.exists(tmp_wav):
            try: os.remove(tmp_wav)
            except Exception: pass

    # Сортируем слова по времени до склейки в фразы: окна тизера и карт идут не по порядку.
    # Пауза < 1.5 с держит единую мысль целиком (вдох/взгляд на карту не рвёт фразу).
    all_words.sort(key=lambda x: (x[0], x[1]))
    phrases = []
    for a, b in all_words:
        if phrases and a - phrases[-1][1] < 1.5:
            phrases[-1][1] = max(phrases[-1][1], b)
        else:
            phrases.append([a, b])

    return [tuple(p) for p in phrases]

def adjust_cuts_to_speech(segments, phrases, limit, tail=3.0, lead=0.4, max_back=15.0, max_fwd=45.0, pad=0.35):
    """Двигает границы кусков так, чтобы не рвать речь:
    начало — к началу фразы (не дальше max_back), конец — до конца фразы + tail (не дальше max_fwd)."""
    result = []
    for s, e in segments:
        ns, ne = s, e
        for a, b in phrases:
            if a - pad <= s <= b:
                ns = max(0.0, min(ns, max(a - lead, s - max_back)))
            if a <= e <= b + pad:
                ne = min(limit, max(ne, min(b + tail, e + max_fwd)))
        result.append([ns, ne])
    return result

def extend_cuts_to_speech(segments, phrases, limit, tail=3.0):
    """Если конец куска попадает на речь — тянем до конца фразы + tail (но не дальше limit)."""
    result = []
    for s, e in segments:
        end = e
        for a, b in phrases:
            if a <= e <= b:
                end = min(limit, max(end, b + tail))
        result.append([s, end])
    return result

_WHISPER_MODEL = None

_WHISPER_LOCK = threading.Lock()

def get_whisper_model():
    """Модель Whisper грузится один раз на процесс (потокобезопасно) — это самая дорогая часть."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        with _WHISPER_LOCK:
            if _WHISPER_MODEL is None:
                has_cuda = False
                try:
                    import torch
                    has_cuda = torch.cuda.is_available()
                except Exception:
                    pass
                _WHISPER_MODEL = WhisperModel(WHISPER_MODEL_NAME, device="cuda" if has_cuda else "cpu",
                                              compute_type="float16" if has_cuda else "int8", cpu_threads=4)
    return _WHISPER_MODEL

def transcribe_range(video_path, start_sec, dur, log=None):
    """Текст куска видео [start, start+dur] одной строкой. Результат кэшируется."""
    if not asr_available():
        return ""
    key = _cache_key(video_path, f"range|{float(start_sec):.2f}|{float(dur):.2f}")
    cached = _cache_load(key)
    if cached is not None:
        return str(cached.get("text", ""))
    ff = find_ffmpeg()
    tmp = os.path.join(_cfg.TEMP_DIR, f"range_{int(time.time()*1000)}_{int(start_sec)}.wav")
    subprocess.run([ff, "-y", "-ss", f"{start_sec:.2f}", "-t", f"{dur:.2f}", "-i", video_path,
                    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp], capture_output=True)
    if not os.path.exists(tmp):
        return ""
    try:
        if active_asr_engine() == "tinyasr":
            try:
                pcm = _load_wav_16k_mono(tmp)
                w_list = get_tinyasr_engine(log=log).transcribe_pcm(pcm, lang="ru", beam=4)
                text = " ".join(w["text"] for w in w_list if w.get("text")).strip()
            except Exception:
                if not WHISPER_AVAILABLE:
                    return ""
                segments, _ = get_whisper_model().transcribe(tmp, language="ru", vad_filter=True, beam_size=1)
                text = " ".join((s.text or "").strip() for s in segments).strip()
        else:
            segments, _ = get_whisper_model().transcribe(tmp, language="ru", vad_filter=True, beam_size=1)
            text = " ".join((s.text or "").strip() for s in segments).strip()
    except Exception:
        return ""
    finally:
        try:
            os.remove(tmp)
        except Exception:
            pass
    _cache_save(key, {"text": text, "video": os.path.abspath(video_path),
                      "model": get_asr_model_tag(), "created": time.time()})
    return text

def transcribe_segments(video_path, log=None):
    """Расшифровка речи с таймкодами: список (секунды, текст). Результат кэшируется."""
    if not asr_available():
        raise RuntimeError("Ни TinyASR, ни faster-whisper не установлены — расшифровать нечем")
    key = _cache_key(video_path, "segments")
    cached = _cache_load(key)
    if cached and cached.get("rows"):
        if log:
            log(f"[КЭШ] Расшифровка уже есть ({len(cached['rows'])} фрагментов) — не трачу время.")
        return [(float(t), str(x)) for t, x in cached["rows"]]
    ff = find_ffmpeg()
    tmp_wav = os.path.join(_cfg.TEMP_DIR, f"desc_{os.getpid()}_{int(time.time()*1000)}.wav")
    _run_tracked([ff, "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
                  "-ar", "16000", "-ac", "1", tmp_wav])
    if not os.path.exists(tmp_wav):
        raise RuntimeError("Не удалось вытащить звук из видео")
    try:
        eng = active_asr_engine()
        if eng == "tinyasr":
            try:
                if log:
                    log("[ОПИСАНИЕ] Распознаю речь через TinyASR (en-ru-uk, CPU INT4)...")
                pcm = _load_wav_16k_mono(tmp_wav)
                w_list = get_tinyasr_engine(log=log).transcribe_pcm(pcm, lang="ru", beam=4, log=log)
                rows = words_to_segments(w_list)
            except CancelledError:
                raise
            except Exception as e:
                if log:
                    log(f"[TINYASR] Ошибка ({e}) — откатываюсь на Whisper...")
                if not WHISPER_AVAILABLE:
                    raise
                eng = "whisper"
        if eng != "tinyasr":
            if log:
                log(f"[ОПИСАНИЕ] Распознаю речь через Whisper ({WHISPER_MODEL_NAME})...")
            model = get_whisper_model()
            segments, _ = model.transcribe(tmp_wav, language="ru", vad_filter=True, beam_size=1)
            rows = []
            for s in segments:
                check_cancelled()
                txt = (s.text or "").strip()
                if txt:
                    rows.append((s.start, txt))
    finally:
        try:
            os.remove(tmp_wav)
        except Exception:
            pass
    if log:
        log(f"[ОПИСАНИЕ] Распознано фрагментов: {len(rows)}")
    _cache_save(key, {"video": os.path.abspath(video_path), "model": get_asr_model_tag(),
                      "rows": [[round(float(t), 3), txt] for t, txt in rows],
                      "created": time.time()})
    return rows

