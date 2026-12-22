import os
import sys
import re
import io
import json
import queue
import base64
import hashlib
import shutil
import subprocess
import threading
import time
import tempfile
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request
import urllib.error
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

try:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "studio_config.json")
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

SAFE_WORDS = {
    "или", "в", "общем", "чего", "там", "человек", "люди", "что", "его", "без", "просто", 
    "либо", "женщина", "девушка", "парень", "буду", "будет", "будут", "виде", "вид", 
    "хоть", "как", "так", "все", "всё", "где", "куда", "когда", "зачем", "почему", 
    "да", "нет", "не", "ни", "он", "она", "они", "мы", "вы", "я", "ты", "был", "была", 
    "были", "есть", "то", "это", "этот", "эта", "эти", "тот", "та", "те", "уже", "еще", 
    "ещё", "тоже", "также", "только", "даже", "вдруг", "сейчас", "потом", "тогда", 
    "здесь", "тут", "туда", "сюда", "откуда", "оттуда", "очень", "много", "мало", 
    "больше", "меньше", "хорошо", "плохо", "можно", "надо", "нужно", "хочу", "хочет", 
    "могу", "может", "хлеб", "колебания", "потребность", "ребенок", "дети", "рубль", 
    "себя", "тебя", "меня", "какого", "такого"
}

DONATION_TRIGGERS = {
    "донат", "задонатил", "рублей", "сообщение", "подписку", "отправил", "голос", 
    "скинул", "спасибо за", "братан", "донейшн", "сотка", "тыща", "озвучка", "подгон",
    "сообщением", "доната", "донатик", "рубликов", "сабку"
}

def find_ffmpeg():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    local_ffmpeg = os.path.join(script_dir, "ffmpeg.exe")
    if os.path.exists(local_ffmpeg):
        return local_ffmpeg
    cwd_ffmpeg = os.path.join(os.getcwd(), "ffmpeg.exe")
    if os.path.exists(cwd_ffmpeg):
        return cwd_ffmpeg
    return shutil.which("ffmpeg") or "ffmpeg"

def open_run_log(prefix="studio"):
    """Открывает файл лога запуска. Возвращает (путь, файл) или (None, None), если папка недоступна."""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        name = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log"
        path = os.path.join(LOG_DIR, name)
        return path, open(path, "a", encoding="utf-8", buffering=1)
    except Exception:
        return None, None

def prune_run_logs(keep=100):
    """Держит в logs/ последние keep файлов, чтобы папка не росла бесконечно."""
    try:
        names = sorted(n for n in os.listdir(LOG_DIR) if n.endswith(".log"))
        for n in names[:-keep]:
            try:
                os.remove(os.path.join(LOG_DIR, n))
            except OSError:
                pass
    except Exception:
        pass

def _config_value(key, default):
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f).get(key, default)
    except Exception:
        return default

def _pick_temp_dir():
    """Временные файлы: env DOTA2STUDIO_TEMP -> temp_dir из конфига -> D:\\Dota2StudioTemp -> системный TEMP."""
    candidates = [
        os.environ.get("DOTA2STUDIO_TEMP", "").strip(),
        str(_config_value("temp_dir", "") or "").strip(),
        "D:\\Dota2StudioTemp",
    ]
    for c in candidates:
        if not c:
            continue
        try:
            os.makedirs(c, exist_ok=True)
            probe = os.path.join(c, f".probe_{os.getpid()}")
            with open(probe, "w", encoding="utf-8") as pf:
                pf.write("ok")
            os.remove(probe)
            return c
        except Exception:
            continue
    return tempfile.gettempdir()

TEMP_DIR = _pick_temp_dir()
try:
    tempfile.tempdir = TEMP_DIR
except Exception:
    pass

_QSV_CACHE = {}

def qsv_available(ffmpeg_bin):
    """Проверка, что Intel Quick Sync реально инициализируется на этой машине."""
    key = ffmpeg_bin or "ffmpeg"
    if key in _QSV_CACHE:
        return _QSV_CACHE[key]
    ok = False
    if not os.environ.get("DOTA2STUDIO_NO_GPU"):
        try:
            # проверяем ровно те опции, которыми потом реально кодируем:
            # некоторые драйверы инициализируются, но падают на global_quality
            res = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                 "-f", "lavfi", "-i", "nullsrc=s=320x180:d=1",
                 "-c:v", "h264_qsv", "-preset", "veryfast",
                 "-global_quality", "22", "-look_ahead", "0",
                 "-f", "null", "-"],
                capture_output=True, timeout=25
            )
            ok = res.returncode == 0
        except Exception:
            ok = False
    _QSV_CACHE[key] = ok
    return ok

def use_qsv(ffmpeg_bin):
    """GPU-кодирование включено по умолчанию; отключается use_gpu_qsv=false в конфиге."""
    if not _config_value("use_gpu_qsv", True):
        return False
    return qsv_available(ffmpeg_bin)

_QSV_PRESETS = {"ultrafast": "veryfast", "superfast": "veryfast", "veryfast": "veryfast",
                "faster": "medium", "fast": "fast", "medium": "medium",
                "slow": "slow", "slower": "slower", "veryslow": "veryslow"}

# Единый цветовой профиль для всех кусков (VOD, интро, реклама):
# разный colorspace/trc внутри concat -c copy заставляет FFmpeg переинициализировать
# filter_complex на вставке рекламы, сбрасывать PTS и дропать кадры.
_COLOR_VF = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
_COLOR_ARGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]

def video_enc_args(ffmpeg_bin, preset="ultrafast", crf=22, fps=60):
    """Аргументы видеокодека: Intel QSV, если доступен, иначе libx264 (как раньше)."""
    if use_qsv(ffmpeg_bin):
        args = ["-c:v", "h264_qsv",
                "-preset", _QSV_PRESETS.get(preset, "veryfast"),
                "-global_quality", str(crf), "-look_ahead", "0"]
    else:
        args = ["-c:v", "libx264", "-preset", preset,
                "-tune", "fastdecode", "-threads", "0", "-crf", str(crf)]
    if fps:
        args += ["-fps_mode", "cfr", "-r", str(fps)]
    return args

def swap_to_cpu(cmd):
    """Переписывает команду ffmpeg с h264_qsv на libx264 — для повторной попытки без GPU."""
    has_bitrate = "-b:v" in cmd
    out, i = [], 0
    while i < len(cmd):
        if cmd[i] == "-c:v" and i + 1 < len(cmd) and cmd[i + 1] == "h264_qsv":
            out += ["-c:v", "libx264", "-preset", "ultrafast",
                    "-tune", "fastdecode", "-threads", "0"]
            if not has_bitrate:
                out += ["-crf", "22"]
            i += 2
            while i < len(cmd) and cmd[i] in ("-preset", "-global_quality", "-look_ahead"):
                i += 2
            continue
        out.append(cmd[i])
        i += 1
    return out

def ffmpeg_reason(stderr):
    """Достаёт из вывода ffmpeg самую информативную строку об ошибке."""
    lines = [l.strip() for l in (stderr or "").splitlines() if l.strip()]
    for l in lines:
        low = l.lower()
        if "error" in low or "invalid" in low or "no such" in low or "not found" in low:
            return l
    return lines[-1] if lines else "неизвестная ошибка"

class CancelledError(RuntimeError):
    """Задача остановлена пользователем кнопкой «Стоп»."""

_CANCEL_EVENT = threading.Event()
_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS = set()

def reset_cancel():
    _CANCEL_EVENT.clear()

def is_cancelled():
    return _CANCEL_EVENT.is_set()

def check_cancelled():
    if _CANCEL_EVENT.is_set():
        raise CancelledError("Остановлено пользователем.")

def request_cancel():
    _CANCEL_EVENT.set()
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass

# Ниже обычного + без мигающего консольного окна: рендер не тормозит GUI и Windows
_SUBPROC_FLAGS = (0x00004000 | 0x08000000) if os.name == "nt" else 0

def _run_tracked(cmd, cwd=None):
    """Запуск процесса с регистрацией для мгновенной остановки кнопкой «Стоп»."""
    check_cancelled()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, errors="replace", creationflags=_SUBPROC_FLAGS)
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(p)
    try:
        out, err = p.communicate()
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(p)
    if is_cancelled():
        raise CancelledError("Остановлено пользователем.")
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)

def _run_tracked_bytes(cmd, cwd=None):
    """Запуск процесса с бинарным stdout и мгновенной поддержкой кнопки «Стоп»."""
    check_cancelled()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         creationflags=_SUBPROC_FLAGS)
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(p)
    try:
        out, err = p.communicate()
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(p)
    if is_cancelled():
        raise CancelledError("Остановлено пользователем.")
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)

@dataclass(frozen=True)
class MontageSnapshot:
    """Неизменяемый снимок настроек вкладки «Монтаж», собранный в главном потоке Tk."""
    target_mins: int
    legacy_mode: bool
    use_chat: bool
    do_teaser: bool
    do_censor: bool
    use_overlay: bool
    do_keep_kills: bool
    do_smooth: bool
    keep_intro: bool
    keep_outro: bool
    smart_fill: bool
    smart_key: str
    chat_json_path: str
    maps: tuple
    draft_mins: tuple
    blur_zones: tuple
    do_tg_full: bool
    tg_full_limit: str
    teaser_cam_on: bool
    teaser_cam_box: tuple
    custom_intro_on: bool
    custom_intro_file: str
    ad_cut_on: bool
    ad_cut_file: str
    ad_cut_times: tuple
    chat_box: tuple
    banner_box: tuple
    audio_delay_ms: int


def _check_temp_disk_space(path, min_gb=12.0, log=None):
    """Предупреждает до старта рендера, если в TEMP_DIR мало свободного места."""
    try:
        os.makedirs(path, exist_ok=True)
        free_gb = shutil.disk_usage(path).free / (1024 ** 3)
        if free_gb < min_gb and log:
            log(f"[ВНИМАНИЕ] В папке временных файлов ({path}) осталось всего {free_gb:.1f} ГБ — длинный рендер может не поместиться!")
        return free_gb
    except Exception:
        return None


def _run_quick(cmd, timeout=30, cwd=None):
    """Быстрый вспомогательный запуск (probe и т.п.) без всплывающих консолей."""
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                          errors="replace", timeout=timeout, creationflags=_SUBPROC_FLAGS)

def _write_concat_list(list_path, names):
    """Пишет list.txt для FFmpeg concat-демуксера с безопасным экранированием кавычек."""
    with open(list_path, "w", encoding="utf-8") as f:
        for n in names:
            safe = str(n).replace("'", r"'\''")
            f.write(f"file '{safe}'\n")

def _prune_dir(folder, keep=1500, suffix=None):
    """Ограничивает число файлов в кэш-папке, удаляя самые старые."""
    try:
        files = [
            os.path.join(folder, n) for n in os.listdir(folder)
            if (suffix is None or n.endswith(suffix))
        ]
        if len(files) <= keep:
            return
        files.sort(key=os.path.getmtime, reverse=True)
        for fp in files[keep:]:
            try:
                os.remove(fp)
            except OSError:
                pass
    except Exception:
        pass

def _protect_secret(secret):
    """Шифрует секрет через Windows DPAPI (привязан к текущему пользователю ОС, без сторонних либ)."""
    val = (secret or "").strip()
    if not val or val.startswith("dpapi:"):
        return val
    if os.name != "nt":
        return val
    try:
        import ctypes
        from ctypes import wintypes

        class DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        raw = val.encode("utf-8")
        buf = ctypes.create_string_buffer(raw, len(raw))
        blob_in = DATA_BLOB(len(raw), buf)
        blob_out = DATA_BLOB()
        if ctypes.windll.crypt32.CryptProtectData(
            ctypes.byref(blob_in), "Dota2Studio", None, None, None, 0, ctypes.byref(blob_out)
        ):
            try:
                enc = ctypes.string_at(blob_out.pbData, blob_out.cbData)
                return "dpapi:" + base64.b64encode(enc).decode("ascii")
            finally:
                ctypes.windll.kernel32.LocalFree(blob_out.pbData)
    except Exception:
        pass
    return val

def _unprotect_secret(stored):
    """Расшифровывает DPAPI-секрет; старые открытые ключи читает как есть."""
    val = (stored or "").strip()
    if not val.startswith("dpapi:"):
        return val
    if os.name != "nt":
        return ""
    try:
        import ctypes
        from ctypes import wintypes

        class DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        raw = base64.b64decode(val[6:])
        buf = ctypes.create_string_buffer(raw, len(raw))
        blob_in = DATA_BLOB(len(raw), buf)
        blob_out = DATA_BLOB()
        if ctypes.windll.crypt32.CryptUnprotectData(
            ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
        ):
            try:
                dec = ctypes.string_at(blob_out.pbData, blob_out.cbData)
                return dec.decode("utf-8", errors="replace").strip()
            finally:
                ctypes.windll.kernel32.LocalFree(blob_out.pbData)
    except Exception:
        pass
    return ""

def ffmpeg_run(cmd, ffmpeg_bin, log=None):
    """Запуск ffmpeg: если GPU-энкодер отказал — один повтор на CPU, чтобы не терять прогон."""
    r = _run_tracked(cmd)
    if r.returncode != 0 and "h264_qsv" in cmd and use_qsv(ffmpeg_bin):
        if log:
            log("[СИСТЕМА] QSV не смог закодировать — повторяю на CPU (libx264)...")
        r = _run_tracked(swap_to_cpu(cmd))
    return r

TG_FULL_LIMITS = {
    "2 ГБ": int(1.95 * 1024 ** 3),
    "4 ГБ (Premium)": int(3.90 * 1024 ** 3),
    "Не резать": None,
    "Без сжатия": None,  # совместимость со старым конфигом
}

def split_video_copy_by_limit(ffmpeg_bin, src_path, out_prefix, total_dur, limit_bytes, log=None):
    """Режет видео на равные части через -c copy без потери качества, чтобы каждая влезла в limit_bytes."""
    _log = log or (lambda _m: None)
    cur_size = os.path.getsize(src_path)
    safe_lim = max(1, int(limit_bytes * 0.94))
    n_parts = max(2, (cur_size + safe_lim - 1) // safe_lim)

    for attempt in range(3):
        part_dur = total_dur / n_parts
        part_files = []
        ok = True
        oversized = False
        for i in range(n_parts):
            check_cancelled()
            p_out = f"{out_prefix}_часть{i + 1}.mp4"
            p_start = i * part_dur
            cmd = [ffmpeg_bin, "-y", "-ss", f"{p_start:.3f}", "-i", src_path]
            if i < n_parts - 1:
                cmd += ["-t", f"{part_dur:.3f}"]
            cmd += ["-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                    "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", p_out]
            res = _run_tracked(cmd)
            if res.returncode != 0 or not os.path.exists(p_out) or os.path.getsize(p_out) < 10000:
                ok = False
                _log(f"[ТГ-ФУЛЛ] Ошибка нарезки части {i + 1}: {ffmpeg_reason(res.stderr)}")
                break
            part_files.append(p_out)
            if os.path.getsize(p_out) > limit_bytes:
                oversized = True

        if ok and not oversized:
            return part_files
        # Если из-за скачка битрейта какая-то часть чуть больше лимита — увеличиваем число частей и перерезаем
        for pf in part_files:
            try:
                os.remove(pf)
            except Exception:
                pass
        if not ok:
            return []
        n_parts += 1
        _log(f"[ТГ-ФУЛЛ] Одна из частей вышла больше лимита — делю на {n_parts} ч...")

    return []

def export_full_maps_for_telegram(ffmpeg_bin, input_path, output_path, parsed_maps_info,
                                  limit_label="2 ГБ", log=None):
    """Вырезает полные катки без цензуры для Telegram (-c copy; при превышении лимита — режет на части без потери качества)."""
    _log = log or (lambda _m: None)
    limit_bytes = TG_FULL_LIMITS.get(limit_label, TG_FULL_LIMITS["2 ГБ"])
    base_no_ext = os.path.splitext(output_path)[0]
    saved = []

    for map_num, m_start, m_end_c, raw_dur in parsed_maps_info:
        check_cancelled()
        out_prefix = f"{base_no_ext}_ТГ_карта{map_num}_фулл"
        tg_out = f"{out_prefix}.mp4"
        _log(f"[ТГ-ФУЛЛ] Карта {map_num}: вырезаю целиком без цензуры ({int(raw_dur // 60)} мин)...")

        cmd_copy = [
            ffmpeg_bin, "-y",
            "-ss", f"{m_start:.3f}",
            "-i", input_path,
            "-t", f"{raw_dur:.3f}",
            "-map", "0:v:0", "-map", "0:a:0?",
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart",
            tg_out,
        ]
        res = _run_tracked(cmd_copy)
        copy_ok = (res.returncode == 0 and os.path.exists(tg_out) and os.path.getsize(tg_out) > 10000)

        if not copy_ok:
            _log(f"[ТГ-ФУЛЛ] Карта {map_num}: копирование потока не подошло — перепаковываю в MP4...")
            cmd_enc = [
                ffmpeg_bin, "-y",
                "-ss", f"{m_start:.3f}",
                "-i", input_path,
                "-t", f"{raw_dur:.3f}",
                "-map", "0:v:0", "-map", "0:a:0?",
                *video_enc_args(ffmpeg_bin, preset="veryfast", crf=22, fps=None),
                "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                "-movflags", "+faststart",
                tg_out,
            ]
            res_enc = ffmpeg_run(cmd_enc, ffmpeg_bin, log=_log)
            if res_enc.returncode != 0 or not os.path.exists(tg_out) or os.path.getsize(tg_out) < 10000:
                _log(f"[ТГ-ФУЛЛ] Ошибка экспорта карты {map_num}: {ffmpeg_reason(res_enc.stderr)}")
                continue

        sz = os.path.getsize(tg_out)
        if limit_bytes is None or sz <= limit_bytes:
            _log(f"[ТГ-ФУЛЛ] Карта {map_num} готова без потери качества: {os.path.basename(tg_out)} ({sz / (1024 * 1024):.0f} МБ)")
            saved.append(tg_out)
            continue

        _log(f"[ТГ-ФУЛЛ] Карта {map_num} весит {sz / (1024 ** 3):.2f} ГБ (> {limit_bytes / (1024 ** 3):.2f} ГБ) — режу на части без потери качества...")
        parts = split_video_copy_by_limit(ffmpeg_bin, tg_out, out_prefix, raw_dur, limit_bytes, log=_log)
        if parts:
            try:
                os.remove(tg_out)
            except Exception:
                pass
            for pf in parts:
                _log(f"[ТГ-ФУЛЛ] Сохранена часть: {os.path.basename(pf)} ({os.path.getsize(pf) / (1024 * 1024):.0f} МБ)")
            saved.extend(parts)
        else:
            _log(f"[ТГ-ФУЛЛ] Не удалось разрезать карту {map_num}, оставлен исходный файл: {os.path.basename(tg_out)}")
            saved.append(tg_out)

    return saved


# ==================== ПРОЗРАЧНЫЙ ЧАТ TWITCH ИЗ JSON (7TV / BTTV / FFZ) ====================

EMOTE_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "emotes")

_TWITCH_NICK_PALETTE = [
    (255, 85, 85), (80, 200, 120), (100, 160, 255), (255, 165, 60),
    (210, 120, 255), (0, 215, 205), (255, 110, 199), (255, 215, 70),
    (130, 230, 90), (140, 180, 255), (255, 130, 95), (90, 225, 255),
]

def video_has_alpha(ffmpeg_bin, path):
    """Определяет, содержит ли видеофайл альфа-канал (прозрачный фон)."""
    if not path or not os.path.exists(path):
        return False
    try:
        info = _run_quick([ffmpeg_bin, "-i", path], timeout=15).stderr
        for line in info.splitlines():
            if "Video:" in line:
                low = line.lower()
                if any(tok in low for tok in ("rgba", "argb", "bgra", "abgr", "yuva", "qtrle", "ap4h")):
                    return True
                break
    except Exception:
        pass
    return False

def extract_frame_pil_fast(ffmpeg_bin, video_path, sec=0.0):
    """Быстро извлекает 1 кадр видео через ffmpeg -ss (0.1-0.2с даже на 15 ГБ VOD) в PIL.Image."""
    if not PIL_AVAILABLE or not video_path or not os.path.exists(video_path):
        return None
    cmd = [
        ffmpeg_bin, "-v", "error",
        "-ss", f"{max(0.0, float(sec)):.2f}",
        "-i", video_path,
        "-frames:v", "1",
        "-f", "image2pipe", "-vcodec", "png", "-",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROC_FLAGS, timeout=15)
        if r.returncode == 0 and r.stdout:
            return Image.open(io.BytesIO(r.stdout)).convert("RGB")
    except Exception:
        pass
    return None

def _load_chat_font(size, bold=False):
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "DejaVuSans-Bold.ttf"]
        if bold else
        ["segoeui.ttf", "arial.ttf", "calibri.ttf", "DejaVuSans.ttf"]
    )
    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    for fn in candidates:
        for base in (win_fonts, ""):
            p = os.path.join(base, fn) if base else fn
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, size)
                except Exception:
                    pass
    return ImageFont.load_default()

def _brighten_nick_color(hex_color, username):
    """Возвращает яркий RGBA-цвет ника, чтобы он читался поверх тёмной игры без фона."""
    if hex_color and isinstance(hex_color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", hex_color.strip()):
        h = hex_color.strip().lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        if lum < 95:
            boost = (95 - lum) / 255.0
            r = min(255, int(r + (255 - r) * (0.45 + boost)))
            g = min(255, int(g + (255 - g) * (0.45 + boost)))
            b = min(255, int(b + (255 - b) * (0.45 + boost)))
        return (r, g, b, 255)
    idx = int(hashlib.md5((username or "user").encode("utf-8")).hexdigest()[:8], 16) % len(_TWITCH_NICK_PALETTE)
    r, g, b = _TWITCH_NICK_PALETTE[idx]
    return (r, g, b, 255)

MAX_HTTP_BYTES = 15 * 1024 * 1024

def _http_get_bytes(url, timeout=10, max_bytes=MAX_HTTP_BYTES):
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError(f"Разрешены только https:// URL (получено: {str(url)[:40]!r})")
    req = urllib.request.Request(url, headers={"User-Agent": "Dota2Studio/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError("Ответ сервера превышает допустимый размер")
        return data

def _http_get_json(url, timeout=10):
    return json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8", errors="replace"))

def _fetch_third_party_emote_catalog(channel_id, log=None):
    """Загружает словарь {код_эмоута: (cache_key, url)} для 7TV, BTTV и FFZ (глобальные + канальные)."""
    _log = log or (lambda _m: None)
    catalog = {}
    cid = str(channel_id or "").strip()

    def _add_7tv_list(items):
        for em in (items or []):
            name = em.get("name")
            eid = em.get("id")
            if not name or not eid:
                continue
            host = (em.get("data") or {}).get("host") or {}
            base_url = host.get("url") or f"https://cdn.7tv.app/emote/{eid}"
            if base_url.startswith("//"):
                base_url = "https:" + base_url
            files = host.get("files") or []
            chosen = None
            for pref in ("2x.webp", "2x.png", "2x.gif", "1x.webp", "1x.png"):
                if any(f.get("name") == pref for f in files):
                    chosen = pref
                    break
            chosen = chosen or "2x.webp"
            catalog[name] = (f"7tv_{eid}_{chosen}", f"{base_url}/{chosen}")

    def _add_ffz_sets(sets_dict):
        for s in (sets_dict or {}).values():
            for em in (s.get("emoticons") or []):
                name = em.get("name")
                eid = em.get("id")
                urls = em.get("urls") or {}
                u = urls.get("2") or urls.get("1") or urls.get("4")
                if name and eid and u:
                    if u.startswith("//"):
                        u = "https:" + u
                    catalog[name] = (f"ffz_{eid}.png", u)

    def _add_bttv_list(items):
        for em in (items or []):
            code = em.get("code")
            eid = em.get("id")
            if code and eid:
                ext = "gif" if em.get("imageType") == "gif" else "png"
                catalog[code] = (f"bttv_{eid}.{ext}", f"https://cdn.betterttv.net/emote/{eid}/2x")

    # Глобальные сначала, канальные поверх (приоритет у канальных)
    sources = [
        ("FFZ global", "https://api.frankerfacez.com/v1/set/global", lambda d: _add_ffz_sets(d.get("sets"))),
        ("BTTV global", "https://api.betterttv.net/3/cached/emotes/global", lambda d: _add_bttv_list(d if isinstance(d, list) else [])),
        ("7TV global", "https://7tv.io/v3/emote-sets/global", lambda d: _add_7tv_list(d.get("emotes"))),
    ]
    if cid:
        sources += [
            ("FFZ channel", f"https://api.frankerfacez.com/v1/room/id/{cid}", lambda d: _add_ffz_sets(d.get("sets"))),
            ("BTTV channel", f"https://api.betterttv.net/3/cached/users/twitch/{cid}",
             lambda d: _add_bttv_list((d.get("channelEmotes") or []) + (d.get("sharedEmotes") or []))),
            ("7TV channel", f"https://7tv.io/v3/users/twitch/{cid}",
             lambda d: _add_7tv_list((d.get("emote_set") or {}).get("emotes"))),
        ]

    for label, url, parser in sources:
        try:
            data = _http_get_json(url, timeout=8)
            parser(data)
        except Exception:
            pass

    _log(f"[ЧАТ-JSON] Каталог 7TV/BTTV/FFZ загружен: {len(catalog)} эмоутов.")
    return catalog

def _decode_emote_frames(raw_bytes, target_h, animate=True):
    """Декодирует статический или анимированный эмоут в [(PIL.Image RGBA, dur_ms), ...]."""
    try:
        im = Image.open(io.BytesIO(raw_bytes))
    except Exception:
        return None
    n_frames = getattr(im, "n_frames", 1) if animate else 1
    n_frames = max(1, min(n_frames, 48))
    frames = []
    for fi in range(n_frames):
        try:
            if n_frames > 1:
                im.seek(fi)
            fr = im.convert("RGBA")
            w, h = fr.size
            if w <= 0 or h <= 0:
                continue
            new_h = max(8, int(target_h))
            new_w = max(8, int(round(w * (new_h / float(h)))))
            new_w = min(new_w, new_h * 4)
            fr = fr.resize((new_w, new_h), Image.Resampling.LANCZOS)
            dur = int(im.info.get("duration", 80) or 80)
            dur = max(30, min(dur, 1000))
            frames.append((fr, dur))
        except Exception:
            break
    return frames if frames else None

def _load_emotes_for_comments(chat_data, comments, emote_h, use_emotes=True, animate=True, log=None):
    """Находит и загружает (с кэшем на диске) только те эмоуты, которые реально встречаются в комментариях."""
    _log = log or (lambda _m: None)
    if not use_emotes:
        return {}, {}

    os.makedirs(EMOTE_CACHE_DIR, exist_ok=True)
    streamer = chat_data.get("streamer") or {}
    channel_id = streamer.get("id") or (comments[0].get("channel_id") if comments else "")

    # 1. Встроенные эмоуты из embeddedData (если JSON скачан с Embed Emotes)
    embedded_twitch = {}
    embedded_third = {}
    ed = chat_data.get("embeddedData") or {}
    for item in (ed.get("firstParty") or []):
        eid = str(item.get("id") or "")
        b64 = item.get("data")
        if eid and b64:
            try:
                embedded_twitch[eid] = base64.b64decode(b64)
            except Exception:
                pass
    for item in (ed.get("thirdParty") or []):
        name = item.get("name")
        b64 = item.get("data")
        if name and b64:
            try:
                embedded_third[name] = base64.b64decode(b64)
            except Exception:
                pass

    # 2. Каталог 7TV / BTTV / FFZ
    catalog = _fetch_third_party_emote_catalog(channel_id, log=_log)

    # 3. Собираем только реально используемые в этих комментариях эмоуты
    needed_twitch = set()
    needed_third = set()
    for c in comments:
        msg = c.get("message") or {}
        frags = msg.get("fragments") or [{"text": msg.get("body") or "", "emoticon": None}]
        for fr in frags:
            emo = fr.get("emoticon")
            if emo and emo.get("emoticon_id"):
                needed_twitch.add(str(emo["emoticon_id"]))
            else:
                for tok in (fr.get("text") or "").split():
                    if tok in embedded_third or tok in catalog:
                        needed_third.add(tok)

    _log(f"[ЧАТ-JSON] Найдено уникальных эмоутов в чате: Twitch={len(needed_twitch)}, 7TV/BTTV/FFZ={len(needed_third)}")

    def _fetch_one(cache_key, url, embedded_raw=None):
        if embedded_raw is not None:
            return _decode_emote_frames(embedded_raw, emote_h, animate=animate)
        safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", cache_key)
        cache_path = os.path.join(EMOTE_CACHE_DIR, safe_fn)
        raw = None
        if os.path.exists(cache_path) and os.path.getsize(cache_path) > 32:
            try:
                with open(cache_path, "rb") as f:
                    raw = f.read()
            except Exception:
                raw = None
        if raw is None:
            try:
                raw = _http_get_bytes(url, timeout=8)
                with open(cache_path, "wb") as f:
                    f.write(raw)
            except Exception:
                return None
        return _decode_emote_frames(raw, emote_h, animate=animate)

    twitch_assets = {}
    third_assets = {}
    tasks = []
    for eid in needed_twitch:
        url = f"https://static-cdn.jtvnw.net/emoticons/v2/{eid}/default/dark/2.0"
        tasks.append(("tw", eid, f"tw_{eid}.bin", url, embedded_twitch.get(eid)))
    for name in needed_third:
        if name in embedded_third:
            tasks.append(("3p", name, f"emb_{name}", "", embedded_third[name]))
        elif name in catalog:
            ckey, url = catalog[name]
            tasks.append(("3p", name, ckey, url, None))

    if tasks:
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = {pool.submit(_fetch_one, ck, u, emb): (kind, key) for kind, key, ck, u, emb in tasks}
            for fut in as_completed(futs):
                kind, key = futs[fut]
                frames = fut.result()
                if frames:
                    if kind == "tw":
                        twitch_assets[key] = frames
                    else:
                        third_assets[key] = frames

    _log(f"[ЧАТ-JSON] Загружено эмоутов для рендера: {len(twitch_assets) + len(third_assets)} шт.")
    _prune_dir(EMOTE_CACHE_DIR, keep=1500)
    return twitch_assets, third_assets

def _prerender_chat_message(comment, width, font_reg, font_bold, twitch_assets, third_assets,
                            outline=True, pad_x=10, line_gap=4, msg_gap=6):
    """Рендерит одно сообщение в прозрачную полоску RGBA + список позиций анимированных эмоутов."""
    commenter = comment.get("commenter") or {}
    nick = commenter.get("display_name") or commenter.get("name") or "anon"
    msg = comment.get("message") or {}
    nick_color = _brighten_nick_color(msg.get("user_color"), nick)
    stroke_w = 2 if outline else 0
    stroke_col = (0, 0, 0, 235)
    text_col = (255, 255, 255, 255)

    # Токенизация: [('nick', 'Nick: '), ('text', 'word '), ('emote', frames), ...]
    tokens = [("nick", f"{nick}: ")]
    frags = msg.get("fragments") or [{"text": msg.get("body") or "", "emoticon": None}]
    for fr in frags:
        emo = fr.get("emoticon")
        if emo and emo.get("emoticon_id"):
            eid = str(emo["emoticon_id"])
            if eid in twitch_assets:
                tokens.append(("emote", twitch_assets[eid]))
            else:
                txt = (fr.get("text") or "").strip()
                if txt:
                    tokens.append(("text", txt + " "))
        else:
            raw_t = fr.get("text") or ""
            for word in raw_t.split():
                if word in third_assets:
                    tokens.append(("emote", third_assets[word]))
                else:
                    tokens.append(("text", word + " "))

    # Замеры и перенос строк
    dummy = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    ddraw = ImageDraw.Draw(dummy)

    def _text_size(s, fnt):
        bb = ddraw.textbbox((0, 0), s, font=fnt, stroke_width=stroke_w)
        return max(1, bb[2] - bb[0]), max(1, bb[3] - bb[1])

    ascent, descent = font_reg.getmetrics()
    base_line_h = ascent + descent + stroke_w * 2
    max_w = max(80, width - pad_x * 2)

    lines = []
    cur_line = []
    cur_x = 0
    cur_h = base_line_h

    for kind, val in tokens:
        if kind == "emote":
            ew, eh = val[0][0].size
            item_w = ew + 4
            item_h = max(base_line_h, eh)
        else:
            fnt = font_bold if kind == "nick" else font_reg
            tw, th = _text_size(val, fnt)
            item_w = tw
            item_h = max(base_line_h, th)

        if cur_line and (cur_x + item_w > max_w):
            lines.append((cur_line, cur_h))
            cur_line = []
            cur_x = 0
            cur_h = base_line_h

        cur_line.append((kind, val, cur_x, item_w, item_h))
        cur_x += item_w
        if item_h > cur_h:
            cur_h = item_h

    if cur_line:
        lines.append((cur_line, cur_h))

    total_h = sum(lh + line_gap for _, lh in lines) + msg_gap
    img = Image.new("RGBA", (width, max(8, total_h)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    anim_slots = []

    y = 2
    for line_items, lh in lines:
        for kind, val, lx, iw, ih in line_items:
            x = pad_x + lx
            if kind == "emote":
                ey = y + max(0, (lh - val[0][0].size[1]) // 2)
                if len(val) > 1:
                    total_ms = sum(d for _, d in val)
                    anim_slots.append((x, ey, val, max(1, total_ms)))
                else:
                    img.alpha_composite(val[0][0], (x, ey))
            else:
                fnt = font_bold if kind == "nick" else font_reg
                col = nick_color if kind == "nick" else text_col
                ty = y + max(0, (lh - base_line_h) // 2)
                draw.text((x, ty), val, font=fnt, fill=col, stroke_width=stroke_w, stroke_fill=stroke_col)
        y += lh + line_gap

    return {"img": img, "h": img.size[1], "anims": anim_slots}

def _compose_chat_frame(visible_msgs, width, height, t_ms):
    """Собирает один прозрачный RGBA-кадр чата (сообщения снизу вверх)."""
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    y = height - 8
    for msg in reversed(visible_msgs):
        mh = msg["h"]
        y -= mh
        if y + mh <= 0:
            break
        if y >= 0:
            canvas.alpha_composite(msg["img"], (0, y))
        else:
            crop_top = -y
            cropped = msg["img"].crop((0, crop_top, width, mh))
            canvas.alpha_composite(cropped, (0, 0))
        for ax, ay, frames, total_ms in msg["anims"]:
            fy = y + ay
            if fy + frames[0][0].size[1] <= 0 or fy >= height:
                continue
            rem = t_ms % total_ms
            acc = 0
            fr_img = frames[0][0]
            for f_im, f_dur in frames:
                acc += f_dur
                if rem < acc:
                    fr_img = f_im
                    break
            if fy >= 0:
                canvas.alpha_composite(fr_img, (ax, fy))
            else:
                c_fr = fr_img.crop((0, -fy, fr_img.size[0], fr_img.size[1]))
                canvas.alpha_composite(c_fr, (ax, 0))
    return canvas

def render_transparent_chat_preview(json_path, width=400, height=650, font_size=20,
                                    use_emotes=True, outline=True, log=None):
    """Рендерит один прозрачный RGBA-кадр превью с сообщениями и эмоутами."""
    if not PIL_AVAILABLE:
        raise RuntimeError("Библиотека Pillow (PIL) не установлена!")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    comments = sorted(data.get("comments") or [], key=lambda c: float(c.get("content_offset_seconds") or 0))
    if not comments:
        raise RuntimeError("В JSON нет сообщений (comments пустой)!")

    # Берём участок, где есть хотя бы 12 сообщений (желательно с эмоутом)
    sample_end = min(len(comments), 25)
    for i, c in enumerate(comments):
        if i >= 10 and ((c.get("message") or {}).get("emoticons")):
            sample_end = min(len(comments), i + 4)
            break
    sample = comments[max(0, sample_end - 18):sample_end]

    font_reg = _load_chat_font(font_size, bold=False)
    font_bold = _load_chat_font(font_size, bold=True)
    emote_h = max(16, int(round(font_size * 1.35)))
    tw_assets, tp_assets = _load_emotes_for_comments(data, sample, emote_h, use_emotes=use_emotes, animate=False, log=log)
    rendered = [_prerender_chat_message(c, width, font_reg, font_bold, tw_assets, tp_assets, outline=outline) for c in sample]
    return _compose_chat_frame(rendered, width, height, 0)

def render_transparent_chat_video(json_path, out_path, ffmpeg_bin, width=400, height=650,
                                  font_size=20, fps=15, start_s=0.0, end_s=None,
                                  use_emotes=True, animate_emotes=True, outline=True, log=None,
                                  progress_cb=None):
    """Рендерит прозрачное видео чата (.mov qtrle RGBA или .webm yuva420p) с Twitch/7TV/BTTV/FFZ эмоутами."""
    if not PIL_AVAILABLE:
        raise RuntimeError("Библиотека Pillow (PIL) не установлена!")
    _log = log or (lambda _m: None)
    _log(f"[ЧАТ-JSON] Читаю {os.path.basename(json_path)}...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_comments = sorted(data.get("comments") or [], key=lambda c: float(c.get("content_offset_seconds") or 0))
    if not all_comments:
        raise RuntimeError("В JSON нет сообщений чата!")

    vid_info = data.get("video") or {}
    vod_end = float(vid_info.get("end") or vid_info.get("length") or 0)
    last_msg_t = float(all_comments[-1].get("content_offset_seconds") or 0) + 5.0
    total_end = float(end_s) if (end_s is not None and end_s > start_s) else max(vod_end, last_msg_t)
    start_s = max(0.0, float(start_s or 0.0))
    dur = max(1.0, total_end - start_s)

    # Берём сообщения в диапазоне (плюс 12 до start_s, чтобы чат не был пустым в начале выбранного отрезка)
    in_range = []
    pre_msgs = []
    for c in all_comments:
        t = float(c.get("content_offset_seconds") or 0)
        if t < start_s:
            pre_msgs.append(c)
        elif t <= total_end:
            in_range.append(c)
    active_comments = pre_msgs[-12:] + in_range
    _log(f"[ЧАТ-JSON] Диапазон: {int(start_s // 60)}:{int(start_s % 60):02d} — {int(total_end // 60)}:{int(total_end % 60):02d} ({int(dur // 60)} мин), сообщений: {len(active_comments)}")

    font_reg = _load_chat_font(font_size, bold=False)
    font_bold = _load_chat_font(font_size, bold=True)
    emote_h = max(16, int(round(font_size * 1.35)))
    tw_assets, tp_assets = _load_emotes_for_comments(
        data, active_comments, emote_h, use_emotes=use_emotes, animate=animate_emotes, log=_log
    )

    # Ленивый кэш отрендеренных сообщений (экономит ОЗУ на 5-часовых VOD)
    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".webm":
        v_codec = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "32", "-deadline", "realtime", "-cpu-used", "6"]
    else:
        v_codec = ["-c:v", "qtrle", "-pix_fmt", "rgba"]

    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "pipe:0",
        *v_codec,
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            creationflags=_SUBPROC_FLAGS)
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)

    total_frames = int(round(dur * fps))
    visible = []
    msg_idx = 0
    n_msgs = len(active_comments)
    last_key = None
    last_bytes = b"\x00\x00\x00\x00" * (width * height)
    last_pct = -1
    t0 = time.time()

    try:
        for f_idx in range(total_frames):
            if f_idx % 30 == 0:
                check_cancelled()
            cur_t = start_s + f_idx / float(fps)
            changed = False
            while msg_idx < n_msgs and float(active_comments[msg_idx].get("content_offset_seconds") or 0) <= cur_t:
                rendered = _prerender_chat_message(
                    active_comments[msg_idx], width, font_reg, font_bold, tw_assets, tp_assets, outline=outline
                )
                visible.append((msg_idx, rendered))
                msg_idx += 1
                changed = True

            # Держим в окне только сообщения, которые реально помещаются по высоте
            if changed and len(visible) > 1:
                acc_h = 0
                keep = 0
                for _, rm in reversed(visible):
                    acc_h += rm["h"]
                    keep += 1
                    if acc_h >= height + 40:
                        break
                if keep < len(visible):
                    visible = visible[-keep:]

            t_ms = int(round(cur_t * 1000))
            anim_state = []
            if animate_emotes:
                for mid, rm in visible:
                    for _, _, frames, total_ms in rm["anims"]:
                        rem = t_ms % total_ms
                        acc = 0
                        fi = 0
                        for idx_f, (_, fd) in enumerate(frames):
                            acc += fd
                            if rem < acc:
                                fi = idx_f
                                break
                        anim_state.append((mid, fi))

            frame_key = (visible[-1][0] if visible else -1, len(visible), tuple(anim_state))
            if frame_key != last_key:
                frame_img = _compose_chat_frame([rm for _, rm in visible], width, height, t_ms)
                last_bytes = frame_img.tobytes()
                last_key = frame_key

            proc.stdin.write(last_bytes)
            pct = int((f_idx + 1) * 100 / max(1, total_frames))
            if progress_cb is not None and f_idx % max(1, fps) == 0:
                el = max(0.1, time.time() - t0)
                frac = (f_idx + 1) / float(max(1, total_frames))
                eta = (el / frac - el) if frac > 0.02 else None
                progress_cb(frac * 100.0, f"Рендер прозрачного чата: {pct}%", eta)
            if pct >= last_pct + 10:
                last_pct = pct
                _log(f"[ЧАТ-JSON] Рендер прозрачного чата: {pct}% ({time.time() - t0:.0f}с)")

        proc.stdin.close()
        err_txt = proc.stderr.read().decode("utf-8", errors="replace")
        proc.wait()
        if is_cancelled():
            raise CancelledError("Остановлено пользователем.")
        if proc.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) < 1024:
            raise RuntimeError(f"FFmpeg ошибка рендера чата: {ffmpeg_reason(err_txt)}")
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    _log(f"[ЧАТ-JSON] Готово за {time.time() - t0:.1f}с: {os.path.basename(out_path)} ({sz_mb:.1f} МБ)")
    return out_path

def ad_probe(ffmpeg_bin, ad_path):
    """(доля кадра под роликом, доля зелёного фона, длительность) — чтобы выбрать способ вставки."""
    try:
        info = subprocess.run([ffmpeg_bin, "-i", ad_path], capture_output=True, text=True, errors="replace").stderr
        m = re.search(r"Video: .*?(\d{2,5})x(\d{2,5})", info)
        d = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", info)
        dur = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else None
        cov = green = None
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            s = min(1080 / w, 1920 / h)
            cov = (w * s) * (h * s) / (1080 * 1920) * 100
        if CV2_AVAILABLE:
            tmp = os.path.join(TEMP_DIR, f"ad_probe_{int(time.time()*1000)}.png")
            subprocess.run([ffmpeg_bin, "-y", "-ss", "1", "-i", ad_path, "-frames:v", "1",
                            "-vf", "scale=270:480", tmp], capture_output=True)
            img = imread_unicode(tmp)
            if img is not None:
                b, g, r = img[:, :, 0].astype(int), img[:, :, 1].astype(int), img[:, :, 2].astype(int)
                green = ((g > 90) & (g - r > 50) & (g - b > 50)).mean() * 100
            if os.path.exists(tmp):
                try: os.remove(tmp)
                except Exception: pass
        return cov, green, dur
    except Exception:
        return None, None, None

def shorts_ad_overlay_filter(stack, ad_at, ad_dur):
    """Хромакей: на время ролика шортс встаёт на паузу — кадр замирает, звук замолкает, потом идёт дальше."""
    end = ad_at + ad_dur
    ms = int(ad_at * 1000)
    return stack + (
        ",fps=60,setsar=1,format=yuv420p,split=2[v1][v2];"
        f"[v1]trim=0:{ad_at:.2f},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={ad_dur:.2f}[vf];"
        f"[v2]trim=start={ad_at:.2f},setpts=PTS-STARTPTS[v2t];"
        "[vf][v2t]concat=n=2:v=1:a=0[base];"
        "[1:v]scale=1080:1920,chromakey=0x00FF00:0.12:0.06,fps=60,"
        f"setpts=PTS+{ad_at:.2f}/TB,format=yuva420p[ad];"
        f"[base][ad]overlay=0:0:eof_action=pass:enable='between(t,{ad_at:.2f},{end:.2f})'[v];"
        "[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[a1][a2];"
        f"[a1]atrim=0:{ad_at:.2f},asetpts=PTS-STARTPTS,apad=pad_dur={ad_dur:.2f}[af];"
        f"[a2]atrim=start={ad_at:.2f},asetpts=PTS-STARTPTS[a2t];"
        "[af][a2t]concat=n=2:v=0:a=1[am];"
        "[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"adelay={ms}|{ms}[aa];"
        "[am][aa]amix=inputs=2:duration=first:normalize=0[a]"
    )

def shorts_ad_splice_filter(stack, ad_at):
    """Ролик без прозрачности: врезается в таймлайн целиком, остальное сдвигается на его длину."""
    return stack + (
        ",fps=60,setsar=1,format=yuv420p,split=2[v1][v2];"
        f"[v1]trim=0:{ad_at},setpts=PTS-STARTPTS,format=yuv420p[va];"
        f"[v2]trim=start={ad_at},setpts=PTS-STARTPTS,format=yuv420p[vb];"
        "[1:v]scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=60,format=yuv420p[v_ad];"
        "[va][v_ad][vb]concat=n=3:v=1:a=0[v];"
        "[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[a1][a2];"
        f"[a1]atrim=0:{ad_at},asetpts=PTS-STARTPTS[aa];"
        f"[a2]atrim=start={ad_at},asetpts=PTS-STARTPTS[ab];"
        "[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[aad];"
        "[aa][aad][ab]concat=n=3:v=0:a=1[a]"
    )

def imread_unicode(path):
    try:
        with open(path, "rb") as f:
            bytes_data = np.frombuffer(f.read(), dtype=np.uint8)
            return cv2.imdecode(bytes_data, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None

def imwrite_unicode(path, img):
    try:
        ext = os.path.splitext(path)[1] or ".png"
        success, buffer = cv2.imencode(ext, img)
        if success:
            with open(path, "wb") as f:
                f.write(buffer)
            return True
    except Exception:
        pass
    return False

def remove_fake_checkerboard_transparency(image_path, logger=None):
    if not CV2_AVAILABLE or not os.path.exists(image_path):
        return image_path

    img = imread_unicode(image_path)
    if img is None:
        return image_path

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

    b, g, r, a = cv2.split(img)

    r_f = r.astype(np.float32)
    g_f = g.astype(np.float32)
    b_f = b.astype(np.float32)

    color_diff = np.maximum(np.abs(r_f - g_f), np.maximum(np.abs(r_f - b_f), np.abs(g_f - b_f)))
    brightness = (r_f + g_f + b_f) / 3.0

    checker_mask = (color_diff < 18) & (brightness > 150)

    if np.count_nonzero(checker_mask) > 100:
        if logger:
            logger("Вырезаем нарисованные квадраты (делаем фон прозрачным)...")
        a[checker_mask] = 0

        cleaned = cv2.merge([b, g, r, a])
        out_name = os.path.join(os.path.dirname(image_path), "clean_transparent_logo.png")
        if imwrite_unicode(out_name, cleaned):
            return out_name

    return image_path

def find_system_font():
    candidates = [
        "C\\:/Windows/Fonts/segoeui.ttf",
        "C\\:/Windows/Fonts/arial.ttf",
        "C\\:/Windows/Fonts/calibri.ttf"
    ]
    for c in candidates:
        normal_p = c.replace("\\:", ":")
        if os.path.exists(normal_p):
            return c
    return "Arial"

def find_default_swears_file():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = ["ru_curse_words.txt", "swears.txt", "russian_swears.txt", "mat.txt"]
    for fname in candidates:
        path = os.path.join(script_dir, fname)
        if os.path.exists(path):
            return path
    return ""

def find_default_overlay_image():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    target_name = "png-transparent-dota-2-the-international-2016-electronic-sports-video-game-others-game-dragon-video-game.png"
    target_path = os.path.join(script_dir, target_name)
    if os.path.exists(target_path):
        return target_path

    for f in os.listdir(script_dir):
        if f.lower().endswith(".png") and ("dragon" in f.lower() or "dota" in f.lower() or "clean" in f.lower()):
            return os.path.join(script_dir, f)
    return ""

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

def parse_time_str(time_str):
    if not time_str or not time_str.strip():
        return None
    # принимаем и «01:00.5», и «01:00,5», и «60.5» — запятая как десятичный разделитель
    cleaned = time_str.strip().replace(",", ".")
    parts = cleaned.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        elif len(parts) == 1:
            return float(parts[0])
    except ValueError:
        return None
    return None

def parse_time_list(text):
    """Разбирает один или несколько таймингов через запятую/точку с запятой: «01:00, 25:00, 50:00»."""
    if not text or not str(text).strip():
        return None
    # если есть только одна запятая и после неё цифры без двоеточия (например «01:00,5»), это дробная секунда
    s = str(text).strip()
    if ";" not in s and s.count(",") == 1 and re.match(r"^\d{1,2}:\d{2},\d+$", s):
        t = parse_time_str(s)
        return [t] if t is not None else None
    raw_parts = [p.strip() for p in re.split(r"[,;]+", s) if p.strip()]
    if not raw_parts:
        return None
    times = []
    for p in raw_parts:
        t = parse_time_str(p)
        if t is None or t < 0:
            return None
        times.append(float(t))
    times.sort()
    # убираем дубли ближе 5 с
    uniq = []
    for t in times:
        if not uniq or t - uniq[-1] >= 5.0:
            uniq.append(t)
    return uniq

def measure_audio_rms(path, ffmpeg_bin, max_sec=120):
    """Средняя громкость (RMS) активных секунд аудиодорожки файла (для выравнивания интро и рекламы)."""
    if not path or not os.path.exists(path):
        return None
    tmp = os.path.join(TEMP_DIR, f"rms_{int(time.time()*1000)}_{os.getpid()}.wav")
    try:
        subprocess.run(
            [ffmpeg_bin, "-y", "-t", str(max_sec), "-i", path,
             "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp],
            capture_output=True, timeout=60
        )
        if not os.path.exists(tmp):
            return None
        _, data = wavfile.read(tmp)
        data = data.astype(np.float32)
        n = len(data) // 16000
        if n <= 0:
            return float(np.sqrt(np.mean(data ** 2))) if len(data) else None
        sec_rms = np.array([np.sqrt(np.mean(data[i * 16000:(i + 1) * 16000] ** 2)) for i in range(n)])
        active = sec_rms[sec_rms > 50.0]
        return float(np.median(active)) if len(active) else float(np.median(sec_rms))
    except Exception:
        return None
    finally:
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except Exception: pass

def match_volume_gain(target_rms, clip_rms):
    """Коэффициент громкости, чтобы подтянуть клип к уровню стрима (ограничен 0.25..2.5)."""
    if not target_rms or not clip_rms or target_rms < 50.0 or clip_rms < 50.0:
        return 1.0
    gain = float(target_rms) / float(clip_rms)
    return max(0.25, min(2.5, gain))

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

def format_time_ms(seconds):
    """Время с миллисекундами: 01:00.500"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:06.3f}"
    return f"{m:02d}:{s:06.3f}"

def format_time_hms(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

def detect_fonbet_box_single_frame(frame, full_w=None, full_h=None):
    """Ищет красную плашку букмекера (Fonbet и аналоги) на кадре/вырезке.
    Устойчива к разрешению (720p/1080p/1440p), учитывает прямоугольность и белый текст на красном."""
    if frame is None or frame.size == 0:
        return None
    fh, fw = frame.shape[:2]
    ref_w = int(full_w or fw)
    ref_h = int(full_h or fh)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 80, 60]), np.array([14, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([162, 80, 60]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(mask1, mask2)

    # Белый текст/логотип внутри красной плашки (отличает баннер от сплошных красных эффектов)
    white_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 65, 255]))

    kw = max(11, int(ref_w * 0.013)) | 1
    kh = max(5, int(ref_h * 0.008)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_w, max_w = max(48, int(ref_w * 0.045)), int(ref_w * 0.38)
    min_h, max_h = max(14, int(ref_h * 0.016)), int(ref_h * 0.16)

    best_box = None
    max_score = 0.0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not (min_w <= w <= max_w and min_h <= h <= max_h):
            continue
        aspect = w / float(h)
        if not (1.6 <= aspect <= 8.0):
            continue
        area = float(w * h)
        extent = cv2.contourArea(cnt) / area
        if extent < 0.42:
            continue
        red_d = cv2.countNonZero(red_mask[y:y + h, x:x + w]) / area
        if red_d < 0.18:
            continue
        white_d = cv2.countNonZero(white_mask[y:y + h, x:x + w]) / area
        # Бонус за наличие белого текста на красном фоне (характерно для FONBET)
        text_factor = (1.0 + 3.0 * min(white_d, 0.35)) if white_d >= 0.02 else 0.55
        score = area * red_d * extent * text_factor
        if score > max_score:
            max_score = score
            best_box = (x, y, w, h)
    return best_box

_CHAT_HYPE_RE = re.compile(
    r"(pog|omegalul|kekw|kek|lul|monka|icant|pepe|clap|hype|pogg|giga|aware|catjam|pausechamp|"
    r"найс|красава|хорош|ебать|жесть|пиздец|сука|ахах|хаха|ору|легенда|батя|соло|рампага|имба|ульта|байбек|рошан|аегис|\?\?\?|!!!)",
    re.IGNORECASE,
)

def analyze_chat_hype(json_path, start_sec, end_sec, logger=None):
    """Анализирует JSON чата TwitchDownloader: возвращает (hype_curve_per_sec, hype_moments).
    hype_curve: np.ndarray длиной int(end_sec - start_sec) с оценкой 0..1 (со сдвигом -7с на задержку зрителей).
    hype_moments: список {'range': [s, e], 'priority': 3500..4400, 'msgs': N, 'z': float}."""
    dur = max(1, int(end_sec - start_sec))
    zeros = np.zeros(dur, dtype=np.float32)
    if not json_path or not os.path.exists(json_path) or dur < 20:
        return zeros, []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return zeros, []

    comments = data.get("comments") or []
    if len(comments) < 20:
        return zeros, []

    raw_score = np.zeros(dur, dtype=np.float32)
    raw_cnt = np.zeros(dur, dtype=np.float32)
    # Реакция зрителей в Twitch-чате приходит в среднем через 6-8 с после события на экране
    chat_lag = 7.0
    for c in comments:
        t = float(c.get("content_offset_seconds") or 0) - chat_lag
        idx = int(t - start_sec)
        if 0 <= idx < dur:
            body = ((c.get("message") or {}).get("body") or "").strip()
            w = 1.0
            if body:
                if _CHAT_HYPE_RE.search(body):
                    w += 0.85
                letters = [ch for ch in body if ch.isalpha()]
                if len(letters) >= 4 and sum(1 for ch in letters if ch.isupper()) / len(letters) >= 0.7:
                    w += 0.45
                if (c.get("message") or {}).get("emoticons"):
                    w += 0.4
            raw_score[idx] += w
            raw_cnt[idx] += 1.0

    # Скользящее окно 7 секунд для устойчивой оценки всплесков
    kernel = np.ones(7, dtype=np.float32)
    smooth = np.convolve(raw_score, kernel, mode="same")
    cnt7 = np.convolve(raw_cnt, kernel, mode="same")

    nonzero = smooth[smooth > 0]
    if len(nonzero) < 15:
        return zeros, []
    med = float(np.median(nonzero))
    mad = float(np.median(np.abs(nonzero - med))) * 1.4826
    scale = max(mad, med * 0.6, 1.5)
    z = (smooth - med) / scale
    hype_curve = np.clip((z - 1.0) / 5.0, 0.0, 1.0).astype(np.float32)

    pks, _ = find_peaks(z, height=3.0, distance=35)
    moments = []
    for p in pks:
        if cnt7[p] < 4.5:
            continue
        t_abs = start_sec + float(p)
        z_val = float(z[p])
        seg_s = max(start_sec, t_abs - 18.0)
        seg_e = min(end_sec, t_abs + 14.0)
        prio = 3500.0 + min(900.0, (z_val - 3.0) * 180.0)
        moments.append({"range": [seg_s, seg_e], "priority": prio, "msgs": int(round(cnt7[p])), "z": z_val})

    moments.sort(key=lambda x: x["priority"], reverse=True)
    moments = moments[:12]
    if logger and moments:
        logger(f"[ЧАТ-ХАЙП] Найдено всплесков чата в карте: {len(moments)} (макс. z={max(m['z'] for m in moments):.1f}).")
    return hype_curve, moments

def _extract_dota_kill_events_and_motion(video_path, start_sec, end_sec, logger=None):
    """Читает полосу счёта (2 узких бокса) + центр экрана (60x34) за один проход 4 fps.
    Кэшируется на диске: повторный прогон «План -> Финал» проходит мгновенно."""
    key = _cache_key(video_path, f"kills_v3|{float(start_sec):.1f}|{float(end_sec):.1f}")
    cached = _cache_load(key)
    if cached and "kill_times" in cached and "vis_1s" in cached:
        return [float(t) for t in cached["kill_times"]], np.array(cached["vis_1s"], dtype=np.float32)

    fps = 4
    BW, BH = 30, 16
    MH = 34
    FW = BW * 2
    FH = BH + MH
    boxes = ((0.45417, 0.011111), (0.53125, 0.011111))
    # fps=4 ставим ДО split/crop/scale — FFmpeg не обрабатывает лишние 56 кадров/с
    fc = (
        f"[0:v]fps={fps},split=3[s0][s1][s2];"
        f"[s0]crop=iw*0.015625:ih*0.014815:iw*{boxes[0][0]}:ih*{boxes[0][1]},scale={BW}:{BH},format=gray[b0];"
        f"[s1]crop=iw*0.015625:ih*0.014815:iw*{boxes[1][0]}:ih*{boxes[1][1]},scale={BW}:{BH},format=gray[b1];"
        f"[b0][b1]hstack[top];"
        f"[s2]crop=iw*0.70:ih*0.65:iw*0.15:ih*0.15,scale={FW}:{MH},format=gray[mid];"
        f"[top][mid]vstack,format=gray[out]"
    )

    cmd = [find_ffmpeg(), "-v", "error", "-ss", f"{start_sec:.2f}", "-to", f"{end_sec:.2f}",
           "-i", video_path, "-filter_complex", fc, "-map", "[out]",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    res = _run_tracked_bytes(cmd)
    raw = res.stdout or b""
    n = len(raw) // (FW * FH)
    if n < 6:
        if logger:
            logger("[CV-ДЕТЕКТОР] Полосу счёта прочитать не удалось.")
        return [], np.zeros(max(1, int(end_sec - start_sec)), dtype=np.float32)

    frames = np.frombuffer(raw[: n * FW * FH], dtype=np.uint8).reshape(n, FH, FW)
    top = frames[:, :BH, :]
    mid = frames[:, BH:, :].astype(np.int16)

    # Посекундная визуальная активность центра экрана (вспышки спеллов / движение камеры в файте)
    mid_diff = np.abs(np.diff(mid, axis=0)).mean(axis=(1, 2))
    dur_sec = max(1, int(end_sec - start_sec))
    vis_1s = np.zeros(dur_sec, dtype=np.float32)
    for sec_i in range(dur_sec):
        a = sec_i * fps
        b = min(len(mid_diff), a + fps)
        if b > a:
            vis_1s[sec_i] = float(mid_diff[a:b].mean())

    # Пошаговый детектор без дрейфа (калиброван по реальному VOD):
    # проверяет резкий скачок в каждом боксе независимо (ловит размены 1-в-1 и быстрые дабл-килы),
    # но игнорирует медленный дрейф полупрозрачного фона и глобальные вспышки/альт-табы.
    mask = (top > 200).astype(np.int16)
    b0 = mask[:, :, :BW]
    b1 = mask[:, :, BW:]
    d0 = np.abs(np.diff(b0, axis=0)).sum(axis=(1, 2))
    d1 = np.abs(np.diff(b1, axis=0)).sum(axis=(1, 2))
    pix0 = b0.sum(axis=(1, 2))
    pix1 = b1.sum(axis=(1, 2))
    dark0 = top[:, :, :BW].mean(axis=(1, 2)) < 140
    dark1 = top[:, :, BW:].mean(axis=(1, 2)) < 140
    in_game = (pix0 >= 4) & (pix0 <= 230) & (pix1 >= 4) & (pix1 <= 230) & dark0 & dark1

    kill_times = []
    last_kill_box_t = [-999.0, -999.0]

    for i in range(1, n - 3):
        if not (in_game[i - 1] and in_game[i] and in_game[i + 1] and in_game[i + 2]):
            continue
        # Отсекаем глобальные вспышки/смену сцены OBS (оба бокса резко меняются на >60 px сразу)
        if int(np.abs(b0[i + 2] - b0[i - 1]).sum()) > 60 and int(np.abs(b1[i + 2] - b1[i - 1]).sum()) > 60:
            continue
        t = start_sec + i / float(fps)
        for bi, (d_arr, b_arr) in enumerate(((d0, b0), (d1, b1))):
            if t - last_kill_box_t[bi] < 1.0:
                continue
            # До шага цифра спокойна (d[i-1] <= 4), скачок за 1 или 2 кадра, затем снова покой
            if d_arr[i - 1] <= 4 and d_arr[i] >= 8 and d_arr[i + 1] <= 4:
                if int(np.abs(b_arr[i + 1] - b_arr[i - 1]).sum()) >= 14:
                    kill_times.append(t)
                    last_kill_box_t[bi] = t
            elif d_arr[i - 1] <= 4 and d_arr[i] >= 6 and d_arr[i + 2] <= 4:
                if int(np.abs(b_arr[i + 2] - b_arr[i - 1]).sum()) >= 14:
                    kill_times.append(t)
                    last_kill_box_t[bi] = t

    kill_times.sort()
    _cache_save(key, {"kill_times": kill_times, "vis_1s": [round(float(x), 3) for x in vis_1s]})
    return kill_times, vis_1s

def detect_dota_kills(video_path, start_sec, end_sec, logger=None, rms_values=None,
                      chat_hype=None, return_details=False):
    """
    Улучшенный детектор тимфайтов Dota 2 (v3):
    - независимый пошаговый счётчик Radiant/Dire без дрейфа (ловит размены 1-в-1 и быстрые мульти-килы);
    - сбалансированный преролл (-14..-20с) и «хвост боя» (+9..+18с) по активности экрана, звуку и чату;
    - склейка байбеков/погонь (разрыв до 22с) и подсчёт kill_count внутри каждого файта.
    """
    if not os.path.exists(video_path) or end_sec - start_sec < 5:
        return []

    kill_times, vis_1s = _extract_dota_kill_events_and_motion(video_path, start_sec, end_sec, logger=logger)
    if not kill_times:
        return []

    dur_sec = max(1, int(end_sec - start_sec))
    # Нормализованная кривая «боевой активности» 0..1: визуальная динамика + звук + чат
    v_p20 = float(np.percentile(vis_1s, 20)) if len(vis_1s) else 0.0
    v_p92 = max(v_p20 + 1.0, float(np.percentile(vis_1s, 92))) if len(vis_1s) else 1.0
    v_norm = np.clip((vis_1s - v_p20) / (v_p92 - v_p20), 0.0, 1.0)

    combat = v_norm.copy()
    if rms_values is not None and len(rms_values) > int(start_sec) + 5:
        r_slice = np.zeros(dur_sec, dtype=np.float32)
        s0 = max(0, int(start_sec))
        e0 = min(len(rms_values), s0 + dur_sec)
        r_slice[: e0 - s0] = rms_values[s0:e0]
        r_p25 = float(np.percentile(r_slice, 25))
        r_p95 = max(r_p25 + 1.0, float(np.percentile(r_slice, 95)))
        r_norm = np.clip((r_slice - r_p25) / (r_p95 - r_p25), 0.0, 1.0)
        combat = 0.55 * v_norm + 0.45 * r_norm

    if chat_hype is not None and len(chat_hype) == dur_sec:
        combat = np.maximum(combat, 0.75 * chat_hype + 0.25 * combat)

    # 1. Группируем килы одного тимфайта (разрыв между соседними килами <= 22 с держит байбеки вместе,
    # но не склеивает отдельные ганги в один бесконечный блок)
    clusters = []
    for kt in kill_times:
        if clusters and (kt - clusters[-1]["last"] <= 22.0):
            clusters[-1]["last"] = kt
            clusters[-1]["kills"] += 1
        else:
            clusters.append({"first": kt, "last": kt, "kills": 1})

    # 2. Натягиваем адаптивные границы (завязка до первого кила + «хвост боя» после последнего)
    fights = []
    for cl in clusters:
        k_first, k_last, k_cnt = cl["first"], cl["last"], cl["kills"]
        base_pre = 16.0 if k_cnt >= 2 else 14.0
        base_post = 10.0 if k_cnt >= 2 else 9.0
        s = max(start_sec, k_first - base_pre)
        e = min(end_sec, k_last + base_post)

        # Откат назад (до -20с) только при действительно высокой активности (смок/инициация)
        min_s = max(start_sec, k_first - 20.0)
        while s - 2.0 >= min_s:
            idx = int(s - start_sec)
            win_c = float(combat[max(0, idx - 3): idx + 1].mean()) if 0 <= idx < dur_sec else 0.0
            if win_c >= 0.65:
                s -= 2.0
            else:
                break

        # «Хвост боя»: тянем до +18с (тимфайт) / +14с (соло) только пока реально идут спеллы/хайп
        max_e = min(end_sec, k_last + (18.0 if k_cnt >= 2 else 14.0))
        while e + 2.0 <= max_e:
            idx = int(e - start_sec)
            win_c = float(combat[idx: min(dur_sec, idx + 4)].mean()) if 0 <= idx < dur_sec else 0.0
            if win_c >= 0.65:
                e += 2.0
            else:
                break

        seg_a = max(0, int(s - start_sec))
        seg_b = min(dur_sec, max(seg_a + 1, int(e - start_sec)))
        peak_c = float(combat[seg_a:seg_b].max()) if seg_b > seg_a else 0.0
        hype_m = float(chat_hype[seg_a:seg_b].max()) if (chat_hype is not None and len(chat_hype) == dur_sec and seg_b > seg_a) else 0.0

        if fights and s <= fights[-1]["range"][1] + 6.0:
            fights[-1]["range"][1] = max(fights[-1]["range"][1], e)
            fights[-1]["kills"] += k_cnt
            fights[-1]["peak_combat"] = max(fights[-1]["peak_combat"], peak_c)
            fights[-1]["chat_hype"] = max(fights[-1]["chat_hype"], hype_m)
        else:
            fights.append({"range": [s, e], "kills": k_cnt, "peak_combat": peak_c, "chat_hype": hype_m})

    if logger:
        multi = sum(1 for f in fights if f["kills"] >= 2)
        logger(f"[CV-ДЕТЕКТОР v3] Смен счёта: {len(kill_times)} -> драк: {len(fights)} (тимфайтов 2+ кила: {multi}).")

    if return_details:
        return fights
    return [f["range"] for f in fights]

def detect_dota_maps(video_path, ffmpeg_bin=None, logger=None, step_sec=15, min_map_sec=720):
    """Быстрый автопоиск границ карт Dota 2 в VOD по наличию панели счёта (1 кадр / step_sec).
    Возвращает до 5 кортежей (start_sec, end_sec) с запасом 2 мин на драфт."""
    if not video_path or not os.path.exists(video_path):
        return []
    ff = ffmpeg_bin or find_ffmpeg()
    BW, BH = 30, 16
    boxes = ((0.45417, 0.011111), (0.53125, 0.011111))
    fc = (
        f"[0:v]fps=1/{int(step_sec)},split=2[s0][s1];"
        f"[s0]crop=iw*0.015625:ih*0.014815:iw*{boxes[0][0]}:ih*{boxes[0][1]},scale={BW}:{BH},format=gray[b0];"
        f"[s1]crop=iw*0.015625:ih*0.014815:iw*{boxes[1][0]}:ih*{boxes[1][1]},scale={BW}:{BH},format=gray[b1];"
        f"[b0][b1]hstack,format=gray[out]"
    )
    cmd = [ff, "-v", "error", "-i", video_path, "-filter_complex", fc,
           "-map", "[out]", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    try:
        raw = _run_tracked_bytes(cmd).stdout
    except CancelledError:
        raise
    except Exception:
        return []
    fw = BW * 2
    n = len(raw) // (fw * BH)
    if n < 10:
        return []
    frames = np.frombuffer(raw[: n * fw * BH], dtype=np.uint8).reshape(n, BH, fw)
    mask = (frames > 200).astype(np.int16)
    pix0 = mask[:, :, :BW].sum(axis=(1, 2))
    pix1 = mask[:, :, BW:].sum(axis=(1, 2))
    # В игре цифры счёта белые (4..220 px), а фон боксов в основном тёмный (< 130 в среднем)
    dark0 = frames[:, :, :BW].mean(axis=(1, 2)) < 130
    dark1 = frames[:, :, BW:].mean(axis=(1, 2)) < 130
    in_game = (pix0 >= 4) & (pix0 <= 220) & (pix1 >= 4) & (pix1 <= 220) & dark0 & dark1

    # Сглаживаем короткие паузы/альт-табы (до 4 мин = 16 сэмплов по 15с)
    raw_spans = []
    start_i = None
    for i, flag in enumerate(in_game):
        if flag and start_i is None:
            start_i = i
        elif not flag and start_i is not None:
            raw_spans.append([start_i * step_sec, i * step_sec])
            start_i = None
    if start_i is not None:
        raw_spans.append([start_i * step_sec, n * step_sec])

    merged = []
    for s, e in raw_spans:
        if merged and s - merged[-1][1] <= 240:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    dur_total = n * step_sec
    maps = []
    for s, e in merged:
        if e - s >= min_map_sec:
            maps.append((max(0.0, s - 120.0), min(float(dur_total), e + 30.0)))
    if logger:
        logger(f"[АВТОКАРТЫ] Найдено карт: {len(maps[:5])}")
    return maps[:5]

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
    if not WHISPER_AVAILABLE or not windows:
        return []

    ff = find_ffmpeg()
    tmp_wav = os.path.join(TEMP_DIR, f"speech_{int(time.time()*1000)}.wav")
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
                segments, _ = get_whisper_model().transcribe(tmp_wav, language="ru", word_timestamps=True,
                                                             vad_filter=True, beam_size=1)
                words = []
                for seg in segments:
                    for w in (seg.words or []):
                        words.append([w0 + w.start, w0 + w.end])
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

def probe_media(ffmpeg_bin, path):
    """(ширина, высота, fps, есть_аудио, длительность) — из заголовка файла."""
    try:
        info = _run_quick([ffmpeg_bin, "-i", path], timeout=20).stderr
    except Exception:
        return None, None, None, False, None
    w = h = fps = dur = None
    m = re.search(r"Video: .*?(\d{2,5})x(\d{2,5})", info)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?) fps", info)
    if m:
        fps = float(m.group(1))
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", info)
    if m:
        dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return w, h, fps, ("Audio:" in info), dur

def output_to_source_time(segments, t_out):
    """Переводит время готового ролика во время исходного VOD по списку склеек."""
    acc = 0.0
    for s, e in segments:
        d = max(0.0, e - s)
        if t_out <= acc + d:
            return s + (t_out - acc)
        acc += d
    return None

def insert_ad_at(video_path, ad_path, at_sec, out_path, ffmpeg_bin, total_hint=None, log_callback=None):
    """Вставляет рекламный ролик в видео на заданном времени. Один проход, без промежуточных файлов."""
    W, H, fps, _, dur = probe_media(ffmpeg_bin, video_path)
    _, _, _, ad_audio, ad_dur = probe_media(ffmpeg_bin, ad_path)
    if not W or not H:
        raise RuntimeError("Не удалось прочитать параметры видео")
    fps = fps or 60
    at = max(0.1, float(at_sec))
    if dur:
        at = min(at, max(0.1, dur - 0.1))

    FMT = "aformat=sample_fmts=fltp:channel_layouts=stereo"
    ad_dur_safe = ad_dur if (ad_dur and ad_dur > 0.05) else 0.0
    fc = (
        f"[0:v]trim=0:{at:.3f},setpts=PTS-STARTPTS,fps={fps:g},setsar=1,format=yuv420p,{_COLOR_VF}[v1];"
        f"[0:v]trim=start={at:.3f},setpts=PTS-STARTPTS,fps={fps:g},setsar=1,format=yuv420p,{_COLOR_VF}[v2];"
        f"[1:v]scale={W}:{H}:force_original_aspect_ratio=decrease,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps:g},format=yuv420p,{_COLOR_VF},setpts=PTS-STARTPTS[vad];"
        "[v1][vad][v2]concat=n=3:v=1:a=0[v];"
        f"[0:a]atrim=0:{at:.3f},asetpts=PTS-STARTPTS,aresample=44100,{FMT},"
        f"apad=whole_dur={at:.3f}[aa1];"
        f"[0:a]atrim=start={at:.3f},asetpts=PTS-STARTPTS,aresample=44100,{FMT}[aa2];"
    )
    src_a = "1:a" if ad_audio else "2:a"
    # звук рекламы подрезаем и добиваем тишиной ровно до длины её видео
    if ad_dur_safe:
        fc += (f"[{src_a}]aresample=44100,{FMT},"
               f"atrim=0:{ad_dur_safe:.3f},apad=whole_dur={ad_dur_safe:.3f}[aad];")
    else:
        fc += f"[{src_a}]aresample=44100,{FMT}[aad];"
    fc += "[aa1][aad][aa2]concat=n=3:v=0:a=1[a]"

    cmd = [ffmpeg_bin, "-y", "-i", video_path, "-i", ad_path]
    if not ad_audio:
        cmd += ["-f", "lavfi", "-t", f"{(ad_dur or 1.0):.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]"]
    cmd += video_enc_args(ffmpeg_bin, "faster", 20, fps)
    cmd += ["-c:a", "aac", "-b:a", "192k", out_path]

    total = total_hint or ((dur or 0) + (ad_dur or 0))
    if log_callback:
        run_ffmpeg_with_progress(cmd, total, log_callback)
    else:
        r = ffmpeg_run(cmd, ffmpeg_bin)
        if r.returncode != 0:
            raise RuntimeError("Не удалось вставить рекламу:\n" + r.stderr.strip()[-400:])
    return out_path

WHISPER_MODEL_NAME = "base"
TRANSCRIPT_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "transcripts")

def _cache_key(video_path, extra=""):
    """Ключ кэша: путь + размер + mtime + модель. Файл изменился — ключ другой."""
    try:
        st = os.stat(video_path)
        raw = f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}|{WHISPER_MODEL_NAME}|{extra}"
    except OSError:
        return None
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]

def _cache_load(key):
    if not key:
        return None
    path = os.path.join(TRANSCRIPT_CACHE_DIR, key + ".json")
    try:
        if time.time() - os.path.getmtime(path) > 30 * 86400:
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def _cache_save(key, payload):
    if not key:
        return
    try:
        os.makedirs(TRANSCRIPT_CACHE_DIR, exist_ok=True)
        path = os.path.join(TRANSCRIPT_CACHE_DIR, key + ".json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, path)
        _prune_transcript_cache()
    except Exception:
        pass

def _prune_transcript_cache(keep=300):
    try:
        files = [os.path.join(TRANSCRIPT_CACHE_DIR, n) for n in os.listdir(TRANSCRIPT_CACHE_DIR)
                 if n.endswith(".json")]
        files.sort(key=os.path.getmtime, reverse=True)
        for f in files[keep:]:
            try:
                os.remove(f)
            except OSError:
                pass
    except Exception:
        pass

def transcript_cache_stats():
    """(сколько файлов, сколько байт) — для doctor и CLI."""
    try:
        files = [os.path.join(TRANSCRIPT_CACHE_DIR, n) for n in os.listdir(TRANSCRIPT_CACHE_DIR)
                 if n.endswith(".json")]
        return len(files), sum(os.path.getsize(f) for f in files)
    except Exception:
        return 0, 0

def clear_transcript_cache():
    try:
        for n in os.listdir(TRANSCRIPT_CACHE_DIR):
            if n.endswith(".json"):
                os.remove(os.path.join(TRANSCRIPT_CACHE_DIR, n))
    except Exception:
        pass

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
    key = _cache_key(video_path, f"range|{float(start_sec):.2f}|{float(dur):.2f}")
    cached = _cache_load(key)
    if cached is not None:
        return str(cached.get("text", ""))
    ff = find_ffmpeg()
    tmp = os.path.join(TEMP_DIR, f"range_{int(time.time()*1000)}_{int(start_sec)}.wav")
    subprocess.run([ff, "-y", "-ss", f"{start_sec:.2f}", "-t", f"{dur:.2f}", "-i", video_path,
                    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp], capture_output=True)
    if not os.path.exists(tmp):
        return ""
    try:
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
                      "model": WHISPER_MODEL_NAME, "created": time.time()})
    return text

def deepseek_pick_shorts(pool, video_path, short_dur, api_key, count, log=None):
    """Оценивает кандидатов по расшифровке и возвращает лучшие count моментов."""
    cands = []
    for p in pool[:max(count * 3, count)]:
        start = max(0, p - int(short_dur * 0.35))
        text = transcribe_range(video_path, start, short_dur, log)
        if text:
            cands.append((p, start, text))
    if len(cands) <= count:
        return sorted(p for p, _, _ in cands) if cands else []

    lines = []
    for i, (p, start, text) in enumerate(cands, 1):
        lines.append(f"{i}) [{format_time_hms(start)}] {text[:400]}")

    prompt = (
        "Ниже куски стрима Dota 2, из которых надо выбрать лучшие для вертикальных Shorts.\n"
        "Оцени каждый от 1 до 10: насколько он зайдёт в коротком видео.\n"
        "Высокий балл — яркая реакция, смешной момент, конфликт, сильная эмоция или понятная мысль.\n"
        "Низкий — бытовуха, молчание, вода, обсуждение настроек, реклама, ничего не происходит.\n"
        "Будь строгим: 8-10 ставь только тем, что реально хочется досмотреть.\n"
        "Ответ: по одной строке на каждый номер, формат «1: 8 - причина в 3-5 слов». Больше ничего.\n\n"
        + "\n".join(lines)
    )
    try:
        answer = deepseek_chat(prompt, api_key, max_tokens=600,
                               system="Ты монтажёр коротких вертикальных видео из стримов Dota 2.")
    except Exception as e:
        if log:
            log(f"[SHORTS] DeepSeek не ответил: {e}")
        return sorted(pool[:count])

    scores = {}
    for line in (answer or "").splitlines():
        m = re.match(r"\s*(\d+)\s*[:.)]\s*(\d+)", line)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(cands):
                scores[idx] = int(m.group(2))
    if not scores:
        if log:
            log("[SHORTS] Не разобрал ответ модели — беру по громкости.")
        return sorted(pool[:count])

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:count]
    if log:
        for idx, sc in ranked:
            log(f"[SHORTS] {sc}/10 — {format_time_hms(cands[idx][1])}: {cands[idx][2][:60]}")
    return sorted(cands[idx][0] for idx, _ in ranked)

def generate_cuts_report(report_path, teaser_segs, story_segs, output_video_path, inserts=None):
    """Создает подробный текстовый отчет со склейками и главами YouTube.
    inserts: [(позиция в склейке, длительность)] — вставки в готовый ролик (интро, реклама),
    они сдвигают всё, что идёт после них."""
    try:
        inserts = sorted(inserts or [])

        def shift(t):
            extra = 0.0
            for pos, dur in inserts:
                if t >= pos:
                    extra += dur
                else:
                    break
            return t + extra

        all_segs = []
        for s, e in teaser_segs:
            all_segs.append({"type": "⚡ Тизер (YouTube-Хук)", "start": s, "end": e})
        for s, e in story_segs:
            all_segs.append({"type": "🎮 Эпизод", "start": s, "end": e})

        out_time = 0.0
        prev_src_end = None

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write(f"ОТЧЕТ О МОНТАЖЕ: ТАЙМКОДЫ ГОТОВОГО ВИДЕО И МЕСТА СКЛЕЕК\n")
            f.write(f"Итоговый файл: {os.path.basename(output_video_path)}\n")
            if inserts:
                for i, (pos, dur) in enumerate(inserts):
                    before = pos + sum(d for p, d in inserts[:i])
                    f.write(f"Вставка на {format_time_hms(before)}: +{dur:.1f} сек\n")
            f.write("=" * 80 + "\n\n")

            f.write("📋 ГОТОВЫЕ ГЛАВЫ ДЛЯ ОПИСАНИЯ НА YOUTUBE:\n")
            temp_time = 0.0
            for idx, item in enumerate(all_segs):
                dur = item["end"] - item["start"]
                f.write(f"{format_time_hms(shift(temp_time))} - {item['type']} #{idx+1}\n")
                temp_time += dur

            f.write("\n" + "=" * 80 + "\n")
            f.write("✂️ ДЕТАЛЬНАЯ ИНФОРМАЦИЯ О СКЛЕЙКАХ (ЧТО И ГДЕ ВЫРЕЗАНО):\n")
            f.write("=" * 80 + "\n\n")

            for idx, item in enumerate(all_segs):
                s_orig, e_orig = item["start"], item["end"]
                seg_dur = e_orig - s_orig
                out_start = shift(out_time)
                out_end = shift(out_time + seg_dur)

                if prev_src_end is not None and s_orig > prev_src_end:
                    skipped = s_orig - prev_src_end
                    f.write(f"--- [СКЛЕЙКА НА {format_time_hms(out_start)}] ВЫРЕЗАНО ИЗ СТРИМА: {format_time_hms(prev_src_end)} -> {format_time_hms(s_orig)} (пропущено {format_time_hms(skipped)}) ---\n")

                f.write(f"• [{format_time_hms(out_start)} - {format_time_hms(out_end)}] {item['type']} #{idx+1} (Длина: {int(seg_dur)} сек)\n")
                f.write(f"    └─ Таймкод в исходном стриме: {format_time_hms(s_orig)} -> {format_time_hms(e_orig)}\n")

                out_time += seg_dur
                prev_src_end = e_orig

        return report_path
    except Exception:
        return None

def media_duration(path, ffmpeg_bin):
    """Длительность файла в секундах через ffmpeg -i (None, если не прочитать)."""
    try:
        info = subprocess.run([ffmpeg_bin, "-hide_banner", "-i", path],
                              capture_output=True, text=True, errors="replace").stderr
        m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", info)
        if m:
            return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    except Exception:
        pass
    return None

def run_ffmpeg_with_progress(cmd, total_duration_sec, log_callback, progress_cb=None):
    """Рендер с прогрессом; при отказе GPU-энкодера повторяет на CPU."""
    try:
        return _run_ffmpeg_progress(cmd, total_duration_sec, log_callback, progress_cb=progress_cb)
    except CancelledError:
        raise
    except RuntimeError:
        if "h264_qsv" in cmd and use_qsv(find_ffmpeg()):
            log_callback("[СИСТЕМА] QSV не смог закодировать — повторяю на CPU (libx264)...")
            return _run_ffmpeg_progress(swap_to_cpu(cmd), total_duration_sec, log_callback, progress_cb=progress_cb)
        raise

def _run_ffmpeg_progress(cmd, total_duration_sec, log_callback, progress_cb=None):
    check_cancelled()
    cmd_with_progress = cmd[:-1] + ["-progress", "pipe:1", cmd[-1]]
    err_log_path = os.path.join(TEMP_DIR, f"ffmpeg_stderr_{os.getpid()}_{int(time.time()*1000)}.log")

    try:
        with open(err_log_path, "w", encoding="utf-8", errors="replace") as err_file:
            process = subprocess.Popen(
                cmd_with_progress,
                stdout=subprocess.PIPE,
                stderr=err_file,
                universal_newlines=True,
                bufsize=1,
                creationflags=_SUBPROC_FLAGS,
            )
            with _ACTIVE_PROCS_LOCK:
                _ACTIVE_PROCS.add(process)

            start_wall = time.time()
            last_log_time = start_wall
            last_ui_time = 0.0
            out_time_sec = 0.0
            fps = "0"

            try:
                for line in process.stdout:
                    if is_cancelled():
                        try:
                            process.terminate()
                        except Exception:
                            pass
                        break
                    line = line.strip()
                    if line.startswith("out_time_us="):
                        try:
                            us = int(line.split("=")[1])
                            out_time_sec = us / 1000000.0
                        except Exception:
                            pass
                    elif line.startswith("fps="):
                        try:
                            fps = line.split("=")[1].strip()
                        except Exception:
                            fps = "0"

                    now = time.time()
                    if total_duration_sec > 0 and progress_cb is not None and (now - last_ui_time >= 0.4):
                        last_ui_time = now
                        frac = max(0.0, min(0.995, out_time_sec / total_duration_sec))
                        elapsed = max(0.1, now - start_wall)
                        eta = (elapsed / frac - elapsed) if frac > 0.02 else None
                        progress_cb(frac, fps, eta)

                    if now - last_log_time >= 3.0 and total_duration_sec > 0:
                        last_log_time = now
                        pct = min(99.0, (out_time_sec / total_duration_sec) * 100.0)
                        cur_m, cur_s = int(out_time_sec // 60), int(out_time_sec % 60)
                        tot_m, tot_s = int(total_duration_sec // 60), int(total_duration_sec % 60)
                        log_callback(f"[ПРОГРЕСС РЕНДЕРА] {pct:.1f}% ({cur_m}:{cur_s:02d} / {tot_m}:{tot_s:02d}) | Скорость: {fps} FPS")

                process.wait()
            finally:
                with _ACTIVE_PROCS_LOCK:
                    _ACTIVE_PROCS.discard(process)

        if is_cancelled():
            raise CancelledError("Остановлено пользователем.")

        if process.returncode != 0:
            err_msg = ""
            if os.path.exists(err_log_path):
                with open(err_log_path, "r", encoding="utf-8", errors="replace") as ef:
                    err_msg = ef.read().strip()[-500:]
            raise RuntimeError(f"FFmpeg ошибка (код {process.returncode}):\n{err_msg}")
    finally:
        if os.path.exists(err_log_path):
            try: os.remove(err_log_path)
            except Exception: pass

    return process.returncode

def download_top_twitch_clips_ytdlp(channel_name, range_code, limit, temp_dir, log_callback):
    ch_clean = (channel_name or "").strip().lstrip("@")
    if not re.fullmatch(r"[A-Za-z0-9_]{2,32}", ch_clean):
        raise RuntimeError(f"Некорректное имя канала Twitch: {channel_name!r}")
    url = f"https://www.twitch.tv/{ch_clean}/clips?filter=clips&range={range_code}"
    log_callback(f"Поиск клипов: {url}")

    os.makedirs(temp_dir, exist_ok=True)
    out_template = os.path.join(temp_dir, "clip_%(autonumber)03d.%(ext)s")

    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--playlist-end", str(limit),
        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "-o", out_template,
        "--print", "after_move:title",
        "--no-warnings",
        "--", url,
    ]

    check_cancelled()
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            creationflags=_SUBPROC_FLAGS,
        )
    except FileNotFoundError:
        raise RuntimeError("Утилита yt-dlp не установлена! Выполните: pip install yt-dlp")

    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(process)
    clip_titles = []
    try:
        for line in process.stdout:
            if is_cancelled():
                try:
                    process.terminate()
                except Exception:
                    pass
                break
            line_s = line.strip()
            if not line_s:
                continue
            if line_s.startswith("["):
                if "Downloading item" in line_s or "Downloading" in line_s:
                    log_callback(f"   {line_s}")
            elif not line_s.startswith(("WARNING:", "ERROR:")):
                clip_titles.append(line_s)
                log_callback(f"[{len(clip_titles)}/{limit}] Загружен: «{line_s}»")
        process.wait()
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(process)
    if is_cancelled():
        raise CancelledError("Остановлено пользователем.")

    mp4_files = sorted([
        os.path.join(temp_dir, f) for f in os.listdir(temp_dir) 
        if f.endswith(".mp4") and os.path.getsize(os.path.join(temp_dir, f)) > 50000
    ])

    results = []
    for i, file_p in enumerate(mp4_files):
        t = clip_titles[i] if i < len(clip_titles) else f"Клип #{i+1}"
        results.append({"path": file_p, "title": t})

    return results

def _ff_path(p):
    """Путь для фильтра ffmpeg: прямые слэши и экранированное двоеточие диска."""
    return "'" + os.path.abspath(p).replace("\\", "/").replace(":", r"\:") + "'"

def detect_banner_box(ffmpeg_bin, path, frames=(0.08, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92)):
    """Ищет статичную плашку букмекера (Fonbet) во всех 4 углах кадра через медианный кадр.
    Движущаяся игра и красные спеллы усредняются, а статичный оверлей OBS остаётся чётким.
    Возвращает (box, подтверждён_ли_по_кадрам). Координаты исходника."""
    if not CV2_AVAILABLE or not os.path.exists(path):
        return None, False
    samples = []
    cap = None
    try:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for f in frames:
            if total > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, max(0, int(total * f))))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                samples.append(frame)
    except Exception:
        pass
    finally:
        if cap is not None:
            cap.release()

    if not samples:
        return None, False

    H, W = samples[0].shape[:2]
    # Временная медиана по 7 кадрам убирает все движущиеся эффекты игры и оставляет только статичный HUD/баннер
    med = np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8) if len(samples) >= 3 else samples[0]

    # Проверяем все 4 угловых зоны (приоритет: правый верх, правый низ, левый верх, левый низ)
    zones = (
        (0.66, 0.00, 0.34, 0.22),
        (0.64, 0.64, 0.36, 0.36),
        (0.00, 0.00, 0.34, 0.22),
        (0.00, 0.64, 0.36, 0.36),
    )

    def _red_density(roi_bgr):
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 80, 60]), np.array([14, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([162, 80, 60]), np.array([180, 255, 255]))
        return cv2.countNonZero(cv2.bitwise_or(m1, m2)) / float(max(1, roi_bgr.shape[0] * roi_bgr.shape[1]))

    best_clean = None
    best_clean_score = 0.0
    fallback = None

    for fx, fy, fw, fh in zones:
        x, y, w, h = int(W * fx), int(H * fy), int(W * fw), int(H * fh)
        box = detect_fonbet_box_single_frame(med[y:y + h, x:x + w], full_w=W, full_h=H)
        if not box:
            continue
        bx, by, bw, bh = box
        gx, gy = x + bx, y + by
        if bw * bh >= w * h * 0.72:
            if fallback is None:
                fallback = (gx, gy, bw, bh)
            continue

        # Проверяем стабильность по отдельным кадрам: настоящий баннер есть минимум на половине кадров
        med_roi = med[gy:gy + bh, gx:gx + bw].astype(np.float32)
        hits = 0
        for fr in samples:
            roi = fr[gy:gy + bh, gx:gx + bw]
            if roi.shape[:2] != (bh, bw):
                continue
            rd = _red_density(roi)
            mad = float(np.mean(np.abs(roi.astype(np.float32) - med_roi)))
            if rd >= 0.16 and mad < 38.0:
                hits += 1

        need_hits = max(1, (len(samples) + 1) // 2)
        if hits >= need_hits:
            sc = (hits / float(len(samples))) * (bw * bh)
            if sc > best_clean_score:
                best_clean_score = sc
                best_clean = (gx, gy, bw, bh)
        elif fallback is None:
            fallback = (gx, gy, bw, bh)

    if best_clean is not None:
        return best_clean, True
    return fallback, False

CLIP_TITLE_ANIMS = [
    "Слайд справа (Ease-Out)",
    "Упругий вылет (Bounce)",
    "Выезд сверху (Drop-In)",
]

def _rounded_rect_mask(h, w, x0, y0, rw, rh, r):
    """Бинарная маска скруглённого прямоугольника (используется в 2x supersampling для идеального сглаживания)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    r = max(1, min(int(r), rw // 2, rh // 2))
    x1, y1 = x0 + rw, y0 + rh
    cv2.rectangle(mask, (x0 + r, y0), (x1 - r, y1), 255, -1)
    cv2.rectangle(mask, (x0, y0 + r), (x1, y1 - r), 255, -1)
    cv2.circle(mask, (x0 + r, y0 + r), r, 255, -1)
    cv2.circle(mask, (x1 - r, y0 + r), r, 255, -1)
    cv2.circle(mask, (x0 + r, y1 - r), r, 255, -1)
    cv2.circle(mask, (x1 - r, y1 - r), r, 255, -1)
    return mask

def _make_liquid_glass_card_png(out_png, card_w, card_h, margin, pill_x, pill_y, pill_w, pill_h):
    """Генерирует RGBA PNG карточки в стиле Apple Liquid Glass (2x сглаживание):
    мягкая тень, дымчатое полупрозрачное стекло, верхний блик, светящаяся стеклянная кромка и капсула бейджа."""
    if not CV2_AVAILABLE:
        return False
    S = 2
    W2, H2 = card_w * S, card_h * S
    m = margin * S
    iw, ih = W2 - m * 2, H2 - m * 2
    rad = max(18, int(min(iw, ih) * 0.24))

    canvas = np.zeros((H2, W2, 4), dtype=np.float32)

    # 1. Мягкая парящая тень под стеклом
    sh_mask = _rounded_rect_mask(H2, W2, m, min(H2 - ih - 2, m + 10), iw, ih, rad)
    sh_blur = cv2.GaussianBlur(sh_mask.astype(np.float32) / 255.0, (0, 0), 16.0)
    canvas[:, :, 3] = np.clip(sh_blur * 125.0, 0, 255)

    # 2. Основное тело дымчатого стекла (полупрозрачный глубокий графит)
    body_mask = _rounded_rect_mask(H2, W2, m, m, iw, ih, rad).astype(np.float32) / 255.0
    yy = np.linspace(0.0, 1.0, H2, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, W2, dtype=np.float32)[None, :]

    # Лёгкий перелив стекла: прохладный верх -> глубокий графит -> еле заметный циановый отблеск снизу справа
    b_ch = 34.0 + 18.0 * (1.0 - yy) + 14.0 * xx * yy
    g_ch = 24.0 + 14.0 * (1.0 - yy) + 10.0 * xx * yy
    r_ch = 18.0 + 10.0 * (1.0 - yy)
    glass_a = 172.0 + 18.0 * (1.0 - yy)  # ~67-74% непрозрачности — читаемо на любом фоне, но видно стекло

    # 3. Верхний зеркальный блик Liquid Glass (верхние 46% карточки)
    rel_y = np.clip((np.arange(H2, dtype=np.float32)[:, None] - m) / float(max(1, ih)), 0.0, 1.0)
    sheen = np.clip(1.0 - rel_y / 0.48, 0.0, 1.0) ** 1.8
    # Плавная «линза» по горизонтали
    rel_x = np.clip((np.arange(W2, dtype=np.float32)[None, :] - m) / float(max(1, iw)), 0.0, 1.0)
    sheen = sheen * (0.65 + 0.35 * (1.0 - np.abs(rel_x - 0.35)))
    b_ch = np.clip(b_ch + sheen * 115.0, 0, 255)
    g_ch = np.clip(g_ch + sheen * 110.0, 0, 255)
    r_ch = np.clip(r_ch + sheen * 105.0, 0, 255)
    glass_a = np.clip(glass_a + sheen * 32.0, 0, 235)

    # Композитинг тела стекла поверх тени
    a_fg = (glass_a / 255.0) * body_mask
    a_bg = canvas[:, :, 3] / 255.0
    a_out = a_fg + a_bg * (1.0 - a_fg)
    safe_a = np.maximum(a_out, 1e-5)
    for c, val in enumerate((b_ch, g_ch, r_ch)):
        canvas[:, :, c] = (val * a_fg + canvas[:, :, c] * a_bg * (1.0 - a_fg)) / safe_a
    canvas[:, :, 3] = a_out * 255.0

    # 4. Светящаяся стеклянная кромка (rim light: ярче сверху/слева, тоньше и мягче снизу/справа)
    inner_mask = _rounded_rect_mask(H2, W2, m + 3, m + 3, iw - 6, ih - 6, max(4, rad - 3)).astype(np.float32) / 255.0
    rim = np.clip(body_mask - inner_mask, 0.0, 1.0)
    rim_bright = 0.42 + 0.58 * np.clip(1.0 - rel_y * 0.85 - rel_x * 0.25, 0.0, 1.0)
    rim_a = rim * rim_bright * 0.82
    a_bg = canvas[:, :, 3] / 255.0
    a_out = rim_a + a_bg * (1.0 - rim_a)
    safe_a = np.maximum(a_out, 1e-5)
    for c, col in enumerate((255.0, 250.0, 245.0)):
        canvas[:, :, c] = (col * rim_a + canvas[:, :, c] * a_bg * (1.0 - rim_a)) / safe_a
    canvas[:, :, 3] = a_out * 255.0

    # 5. Внутренняя матовая стеклянная капсула для «КЛИП #01»
    px, py, pw, ph = pill_x * S, pill_y * S, pill_w * S, pill_h * S
    pr = ph // 2
    p_mask = _rounded_rect_mask(H2, W2, px, py, pw, ph, pr).astype(np.float32) / 255.0
    p_in = _rounded_rect_mask(H2, W2, px + 2, py + 2, pw - 4, ph - 4, max(2, pr - 2)).astype(np.float32) / 255.0
    p_rim = np.clip(p_mask - p_in, 0.0, 1.0)

    pa = p_mask * 0.20 + p_rim * 0.45
    a_bg = canvas[:, :, 3] / 255.0
    a_out = pa + a_bg * (1.0 - pa)
    safe_a = np.maximum(a_out, 1e-5)
    for c in range(3):
        canvas[:, :, c] = (255.0 * pa + canvas[:, :, c] * a_bg * (1.0 - pa)) / safe_a
    canvas[:, :, 3] = a_out * 255.0

    final = cv2.resize(np.clip(canvas, 0, 255).astype(np.uint8), (card_w, card_h), interpolation=cv2.INTER_AREA)
    return imwrite_unicode(out_png, final)

def _clip_title_card_chain(in_label, out_label, title_file, clip_num, title_len,
                           W, H, fps, dur, title_y, font_file, anim_style,
                           inputs, tmp_dir):
    """Строит карточку названия клипа в стиле Apple Liquid Glass (без надписи TOP CLIPS):
    скруглённое матовое стекло с бликом и кромкой, капсула «КЛИП #01» и крупный белый заголовок."""
    show_dur = min(6.5, max(2.2, dur - 0.25))
    fs = max(28, int(H * 0.038))
    sub_fs = max(17, int(fs * 0.52))
    badge_txt = f"КЛИП #{clip_num:02d}"

    # Для Liquid Glass предпочитаем чистый Segoe UI Semibold/Bold (ближе всего к Apple SF Pro)
    glass_font = font_file
    for cand in ("C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeuib.ttf"):
        if os.path.exists(cand):
            glass_font = cand.replace(":", "\\:")
            break

    margin = 16  # запас под мягкую тень
    pad_x = max(26, int(W * 0.016))
    est_text_w = int(min(48, max(12, title_len)) * fs * 0.60)
    inner_w = max(440, min(int(W * 0.62), pad_x * 2 + est_text_w + 18))
    inner_h = max(112, int(fs * 2.95))
    card_w = inner_w + margin * 2
    card_h = inner_h + margin * 2

    pill_w = max(128, int(sub_fs * 6.5))
    pill_h = max(30, int(sub_fs * 1.60))
    pill_x = margin + pad_x
    pill_y = margin + max(14, int(inner_h * 0.14))
    title_ty = pill_y + pill_h + max(10, int(inner_h * 0.10))

    tx = max(12, W - card_w - 22)
    ty = max(14, min(H - card_h - 16, int(title_y) - margin))
    in_t = 0.55
    out_t = 0.45
    out_s = max(in_t + 0.4, show_dur - out_t)

    card_png = os.path.join(tmp_dir, f"glass_card_{clip_num:03d}.png")
    has_png = _make_liquid_glass_card_png(card_png, card_w, card_h, margin, pill_x, pill_y, pill_w, pill_h)

    if has_png:
        card_idx = inputs.count("-i")
        inputs += ["-loop", "1", "-t", f"{show_dur:.3f}", "-i", card_png]
        src_prefix = f"[{card_idx}:v]fps={fps:g},format=rgba,"
    else:
        src_prefix = f"color=c=0x141A24@0.78:s={card_w}x{card_h}:r={fps:g}:d={show_dur:.3f},format=rgba,"

    card_chains = [
        src_prefix +
        f"drawtext=fontfile='{glass_font}':text='{badge_txt}':"
        f"fontcolor=white@0.95:fontsize={sub_fs}:x={pill_x + 18}:y={pill_y + (pill_h - sub_fs) // 2}:"
        f"shadowcolor=black@0.45:shadowx=0:shadowy=1,"
        f"drawtext=fontfile='{glass_font}':textfile={_ff_path(title_file)}:"
        f"fontcolor=white:fontsize={fs}:x={pill_x}:y={title_ty}:"
        f"shadowcolor=black@0.65:shadowx=0:shadowy=2,"
        f"fade=t=in:st=0:d=0.30:alpha=1,fade=t=out:st={out_s:.3f}:d={out_t:.3f}:alpha=1[tcard]"
    ]

    style = anim_style or CLIP_TITLE_ANIMS[0]
    if "Bounce" in style or "Упругий" in style:
        ox = (
            f"if(lt(t\\,0.70)\\,{tx}+({W + 30 - tx})*exp(-6.5*t)*cos(11*t)\\,"
            f"if(gt(t\\,{out_s:.3f})\\,{tx}+({W + 30 - tx})*pow((t-{out_s:.3f})/{out_t:.3f}\\,3)\\,{tx}))"
        )
        oy = str(ty)
    elif "Drop" in style or "сверху" in style:
        ox = str(tx)
        oy = (
            f"if(lt(t\\,{in_t:.3f})\\,{ty}-({ty + card_h + 20})*pow(1-t/{in_t:.3f}\\,3)\\,"
            f"if(gt(t\\,{out_s:.3f})\\,{ty}-({ty + card_h + 20})*pow((t-{out_s:.3f})/{out_t:.3f}\\,3)\\,{ty}))"
        )
    else:
        ox = (
            f"if(lt(t\\,{in_t:.3f})\\,{tx}+({W + 30 - tx})*pow(1-t/{in_t:.3f}\\,3)\\,"
            f"if(gt(t\\,{out_s:.3f})\\,{tx}+({W + 30 - tx})*pow((t-{out_s:.3f})/{out_t:.3f}\\,3)\\,{tx}))"
        )
        oy = str(ty)

    card_chains.append(
        f"[{in_label}][tcard]overlay=x='{ox}':y='{oy}':eof_action=pass:shortest=0:"
        f"enable='between(t,0,{show_dur:.3f})'[{out_label}]"
    )
    return card_chains

def _blur_box_chains(in_label, out_label, fx, fy, fw, fh, tag="b0", enable_expr=""):
    """Размывает прямоугольную область кадра (3-проходный boxblur ≈ гауссово размытие).
    Безопасно подбирает радиус под размеры области, чтобы FFmpeg не падал на узких плашках."""
    fw = max(8, int(fw) & ~1)
    fh = max(8, int(fh) & ~1)
    min_dim = min(fw, fh)
    lr = max(2, min(20, min_dim // 2 - 1))
    cr = max(1, min(10, min_dim // 4 - 1))
    return [
        f"[{in_label}]split=2[{tag}_main][{tag}_src]",
        f"[{tag}_src]crop={fw}:{fh}:{int(fx)}:{int(fy)},"
        f"boxblur=luma_radius={lr}:luma_power=3:chroma_radius={cr}:chroma_power=2[{tag}_blur]",
        f"[{tag}_main][{tag}_blur]overlay={int(fx)}:{int(fy)}{enable_expr}[{out_label}]",
    ]

def build_clips_compilation(clip_items, out_path, ffmpeg_bin, titles=True, fade=True,
                            blur_banner=True, overlay_png=None, log=None, title_anim=None,
                            manual_box=None, manual_boxes=None, manual_ref=(1920, 1080),
                            extra_boxes=None):
    """Нормализует клипы, накладывает анимированные титры, размывает плашку баннера и склеивает в один ролик."""
    if not clip_items:
        raise RuntimeError("Клипы не скачались")

    W, H, fps, _, _ = probe_media(ffmpeg_bin, clip_items[0]["path"])
    W, H = W or 1920, H or 1080
    fps = fps or 60

    tmp_dir = os.path.join(TEMP_DIR, "clips_norm")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    hide_banner = bool(blur_banner or (overlay_png and os.path.exists(overlay_png)))

    font_file = "C\\:/Windows/Fonts/arialbd.ttf"
    if not os.path.exists("C:/Windows/Fonts/arialbd.ttf"):
        font_file = find_system_font()

    names = []
    entries = []
    acc = 0.0

    def _scale_box(b_raw, ref_wh):
        mx0, my0, mw0, mh0 = b_raw
        rw, rh = ref_wh or (1920, 1080)
        rw, rh = max(1, int(rw)), max(1, int(rh))
        return (
            max(0, int(mx0 * W / rw)),
            max(0, int(my0 * H / rh)),
            max(8, int(mw0 * W / rw)),
            max(8, int(mh0 * H / rh)),
        )

    raw_manual = list(manual_boxes or [])
    if manual_box and not raw_manual:
        raw_manual = [manual_box]
    scaled_manual_boxes = [_scale_box(b, manual_ref) for b in raw_manual]
    scaled_extra_boxes = [_scale_box(b, manual_ref) for b in (extra_boxes or [])]

    # Если задана ручная область — используем её напрямую (масштабируя под WxH);
    # иначе ищем плашку автоматически по всем клипам (медианный кадр + консенсус)
    boxes = [(None, False)] * len(clip_items)
    norm_clean = []
    canonical_norm = None
    if hide_banner and scaled_manual_boxes:
        if log:
            desc = ", ".join(f"({b[0]},{b[1]} {b[2]}x{b[3]})" for b in scaled_manual_boxes)
            log(f"[КЛИПЫ] Ручные зоны размытия: {desc}")
    elif hide_banner:
        for j, item in enumerate(clip_items):
            check_cancelled()
            sw, sh, _, _, _ = probe_media(ffmpeg_bin, item["path"])
            b, clean = detect_banner_box(ffmpeg_bin, item["path"])
            boxes[j] = (b, clean)
            if clean and b and sw and sh:
                norm_clean.append((b[0] / sw, b[1] / sh, b[2] / sw, b[3] / sh))
        if norm_clean:
            # Находим самый плотный кластер (основное положение плашки на стриме) и берём медиану
            best_cluster = []
            for nb in norm_clean:
                cx0, cy0 = nb[0] + nb[2] * 0.5, nb[1] + nb[3] * 0.5
                cl = [o for o in norm_clean
                      if abs((o[0] + o[2] * 0.5) - cx0) < 0.06 and abs((o[1] + o[3] * 0.5) - cy0) < 0.06]
                if len(cl) > len(best_cluster):
                    best_cluster = cl
            arr = np.array(best_cluster, dtype=np.float32)
            canonical_norm = tuple(float(v) for v in np.median(arr, axis=0))
            if log:
                log(f"[КЛИПЫ] Плашка найдена в {len(norm_clean)}/{len(clip_items)} клипах "
                    f"(размытие: x={int(canonical_norm[0]*W)}, y={int(canonical_norm[1]*H)}, "
                    f"{int(canonical_norm[2]*W)}x{int(canonical_norm[3]*H)})")
        elif log:
            log("[КЛИПЫ] Плашку не нашёл — размытие не требуется")

    for i, item in enumerate(clip_items):
        check_cancelled()
        path = item["path"]
        title = " ".join((item.get("title") or "").split())
        src_w, src_h, _, has_audio, dur = probe_media(ffmpeg_bin, path)
        if not src_w or not src_h or not dur:
            if log:
                log(f"[КЛИПЫ] Пропуск {os.path.basename(path)}: файл не читается")
            continue
        src_w, src_h = src_w or W, src_h or H

        inputs = ["-i", path]
        chains = [
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            f"setsar=1,fps={fps:g},format=yuv420p,{_COLOR_VF}[base]"
        ]
        cur = "base"
        title_y = 38

        if hide_banner:
            blur_rects = []
            if scaled_manual_boxes:
                for bx, by, bw, bh in scaled_manual_boxes:
                    fx, fy = max(0, bx), max(0, by)
                    blur_rects.append((fx, fy, min(W - fx, bw), min(H - fy, bh)))
            else:
                b, clean = boxes[i]
                box = None
                if clean and b:
                    box = (int(b[0] * W / src_w), int(b[1] * H / src_h),
                           int(b[2] * W / src_w), int(b[3] * H / src_h))
                elif canonical_norm is not None:
                    box = (int(canonical_norm[0] * W), int(canonical_norm[1] * H),
                           int(canonical_norm[2] * W), int(canonical_norm[3] * H))
                elif b:
                    box = (int(b[0] * W / src_w), int(b[1] * H / src_h),
                           int(b[2] * W / src_w), int(b[3] * H / src_h))
                if box:
                    bx, by, bw, bh = box
                    mx = max(6, int(bw * 0.08))
                    my = max(6, int(bh * 0.14))
                    fx, fy = max(0, bx - mx), max(0, by - my)
                    blur_rects.append((fx, fy, min(W - fx, bw + mx * 2), min(H - fy, bh + my * 2)))

            for bx, by, bw, bh in scaled_extra_boxes:
                fx, fy = max(0, bx), max(0, by)
                blur_rects.append((fx, fy, min(W - fx, bw), min(H - fy, bh)))

            for b_idx, (fx, fy, fw2, fh2) in enumerate(blur_rects):
                if fw2 < 8 or fh2 < 8:
                    continue
                next_lbl = f"ov{b_idx}"
                chains.extend(_blur_box_chains(cur, next_lbl, fx, fy, fw2, fh2, tag=f"b{b_idx}"))
                cur = next_lbl
                if fx > W * 0.45 and fy < H * 0.30:
                    title_y = max(title_y, min(H - 140, fy + fh2 + 20))

        if titles and title:
            short_title = (title[:47] + "…") if len(title) > 48 else title
            tf = os.path.join(tmp_dir, f"title_{i:03d}.txt")
            with open(tf, "w", encoding="utf-8") as f:
                f.write(short_title)
            chains.extend(_clip_title_card_chain(
                cur, "txt", tf, i + 1, len(short_title),
                W, H, fps, dur, title_y, font_file, title_anim,
                inputs, tmp_dir
            ))
            cur = "txt"

        if fade and dur > 1.2:
            chains.append(f"[{cur}]fade=t=in:st=0:d=0.2,fade=t=out:st={max(0.0, dur - 0.2):.2f}:d=0.2[v]")
            cur = "v"

        a_idx = "0:a"
        if not has_audio:
            a_idx = str(inputs.count("-i"))
            inputs += ["-f", "lavfi", "-t", f"{max(1.0, dur):.3f}", "-i", "anullsrc=r=44100:cl=stereo"]

        name = f"norm_{i:03d}.mkv"
        out_i = os.path.join(tmp_dir, name)
        head = ["-filter_complex", ";".join(chains), "-map", f"[{cur}]"]
        tail = video_enc_args(ffmpeg_bin, "ultrafast", 22, fps) + _COLOR_ARGS + [
            "-c:a", "aac", "-b:a", "192k", "-t", f"{dur:.3f}", out_i
        ]

        r = ffmpeg_run([ffmpeg_bin, "-y"] + inputs + head + ["-map", a_idx] + tail, ffmpeg_bin, log)
        if r.returncode != 0 and has_audio:
            # частая причина нулевых кадров у клипов Twitch — битая аудиодорожка
            if log:
                log(f"[КЛИПЫ] Клип {i + 1}: звук не читается, подставляю тишину")
            s_idx = inputs.count("-i")
            inputs2 = inputs + ["-f", "lavfi", "-t", f"{max(1.0, dur):.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
            r = ffmpeg_run([ffmpeg_bin, "-y"] + inputs2 + head + ["-map", str(s_idx)] + tail, ffmpeg_bin, log)

        if r.returncode != 0:
            if log:
                log(f"[КЛИПЫ] Клип {i + 1} ({os.path.basename(path)}) не обработался — пропускаю: "
                    f"{ffmpeg_reason(r.stderr)}")
            continue
        names.append(name)
        real_dur = probe_media(ffmpeg_bin, os.path.join(tmp_dir, name))[4] or dur
        entries.append((acc, real_dur, title))
        acc += real_dur
        if log:
            log(f"[КЛИПЫ] {i + 1}/{len(clip_items)} готов" + (f": {title[:40]}" if title else ""))

    if not names:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError("Ни один клип не удалось обработать — смотри причины в логе")

    _write_concat_list(os.path.join(tmp_dir, "list.txt"), names)
    r = _run_tracked([ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", "list.txt",
                      "-c", "copy", os.path.abspath(out_path)], cwd=tmp_dir)
    if r.returncode != 0:
        raise RuntimeError("Не удалось склеить клипы:\n" + r.stderr.strip()[-300:])

    report = os.path.splitext(out_path)[0] + "_таймкоды.txt"
    try:
        with open(report, "w", encoding="utf-8") as f:
            f.write("СБОРНИК КЛИПОВ — ТАЙМКОДЫ\n")
            f.write(f"Файл: {os.path.basename(out_path)}\n")
            f.write(f"Клипов: {len(entries)}, длительность: {format_time_hms(acc)}\n\n")
            f.write("ГОТОВЫЕ ГЛАВЫ ДЛЯ ОПИСАНИЯ НА YOUTUBE:\n")
            for st, d, t in entries:
                f.write(f"{format_time_hms(st)} - {t or 'клип'} ({format_time_hms(d)})\n")
        if log:
            log(f"[КЛИПЫ] Таймкоды: {os.path.basename(report)}")
    except Exception as e:
        if log:
            log(f"[КЛИПЫ] Не удалось записать таймкоды: {e}")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_path

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"

def deepseek_chat(prompt, api_key, system=None, model="deepseek-chat", max_tokens=2000, timeout=120):
    """Запрос к DeepSeek (OpenAI-совместимый API). Без сторонних библиотек."""
    key = (api_key or "").strip()
    if not key:
        raise RuntimeError("Не указан ключ DeepSeek — впиши его в поле или задай DEEPSEEK_API_KEY")
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": max_tokens,
        "stream": False,
    }, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(DEEPSEEK_URL, data=body, headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        if e.code == 401:
            raise RuntimeError("DeepSeek: неверный ключ (401)")
        if e.code == 402:
            raise RuntimeError("DeepSeek: на балансе нет денег (402)")
        raise RuntimeError(f"DeepSeek вернул {e.code}: {detail or e.reason}")
    except Exception as e:
        raise RuntimeError(f"Нет связи с DeepSeek: {e}")
    try:
        return data["choices"][0]["message"]["content"]
    except Exception:
        raise RuntimeError("DeepSeek ответил неожиданным форматом")

def transcribe_segments(video_path, log=None):
    """Расшифровка речи с таймкодами: список (секунды, текст). Результат кэшируется."""
    if not WHISPER_AVAILABLE:
        raise RuntimeError("faster-whisper не установлен — расшифровать нечем")
    key = _cache_key(video_path, "segments")
    cached = _cache_load(key)
    if cached and cached.get("rows"):
        if log:
            log(f"[КЭШ] Расшифровка уже есть ({len(cached['rows'])} фрагментов) — не трачу время.")
        return [(float(t), str(x)) for t, x in cached["rows"]]
    ff = find_ffmpeg()
    tmp_wav = os.path.join(TEMP_DIR, f"desc_{os.getpid()}_{int(time.time()*1000)}.wav")
    _run_tracked([ff, "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
                  "-ar", "16000", "-ac", "1", tmp_wav])
    if not os.path.exists(tmp_wav):
        raise RuntimeError("Не удалось вытащить звук из видео")
    has_cuda = False
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except Exception:
        pass
    try:
        if log:
            log("[ОПИСАНИЕ] Распознаю речь (это самый долгий шаг)...")
        model = get_whisper_model()
        segments, _ = model.transcribe(tmp_wav, language="ru", vad_filter=True, beam_size=1)
        rows = []
        for s in segments:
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
    _cache_save(key, {"video": os.path.abspath(video_path), "model": WHISPER_MODEL_NAME,
                      "rows": [[round(float(t), 3), txt] for t, txt in rows],
                      "created": time.time()})
    return rows

def read_chapters(video_path):
    """Ищет рядом с видео файл таймкодов от монтажа/сборника и достаёт главы [(секунды, название)]."""
    base = os.path.splitext(os.path.abspath(video_path))[0]
    d, name = os.path.split(base)

    # видео могло быть получено из готового ролика: _WITH_AD, _MUTED, _OVERLAY и т.п.
    stems = [name.lower()]
    cur = name.lower()
    for _ in range(4):
        trimmed = False
        for suf in ("_with_ad", "_muted", "_overlay", "_final_series", "_shorts", "_with_ad_"):
            if cur.endswith(suf) and len(cur) > len(suf):
                cur = cur[: -len(suf)]
                if cur not in stems:
                    stems.append(cur)
                trimmed = True
                break
        if not trimmed:
            break

    candidates = []
    try:
        for f in os.listdir(d or "."):
            low = f.lower()
            if not low.endswith(".txt") or ("таймкод" not in low and "глав" not in low):
                continue
            for rank, stem in enumerate(stems):
                if low.startswith(stem):
                    candidates.append((rank, os.path.join(d, f)))
                    break
    except Exception:
        return []
    if not candidates:
        return []
    candidates.sort()

    chapters = []
    in_block = False
    try:
        with open(candidates[0][1], encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.rstrip("\n")
                if "ГОТОВЫЕ ГЛАВЫ" in s:
                    in_block = True
                    continue
                if not in_block:
                    continue
                if not s.strip():
                    if chapters:
                        break
                    continue
                m = re.match(r"\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*[-–—]\s*(.+)", s)
                if m:
                    t = parse_time_str(m.group(1))
                    if t is not None:
                        title = re.sub(r"\s*\(\d{1,2}:\d{2}(?::\d{2})?\)\s*$", "", m.group(2)).strip()
                        chapters.append((t, title))
    except Exception:
        return []
    return chapters

def shift_chapters_file(src_video, out_video, at_sec, dur, log=None):
    """После вставки рекламы пишет такой же файл глав для нового ролика, со сдвигом."""
    chapters = read_chapters(src_video)
    if not chapters or not dur:
        return None
    out_txt = os.path.splitext(os.path.abspath(out_video))[0] + "_таймкоды.txt"
    try:
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write("ГОТОВЫЕ ГЛАВЫ ДЛЯ ОПИСАНИЯ НА YOUTUBE:\n")
            for t, title in chapters:
                shifted = t + dur if t >= at_sec else t
                f.write(f"{format_time_hms(shifted)} - {title}\n")
        if log:
            log(f"[РЕКЛАМА] Главы пересчитаны: {os.path.basename(out_txt)}")
        return out_txt
    except Exception as e:
        if log:
            log(f"[РЕКЛАМА] Не удалось записать главы: {e}")
        return None

def _fix_chapters(answer, chapters):
    """Ставит в главы реальные таймкоды, оставляя названия от модели."""
    lines = answer.splitlines()
    out, i = [], 0
    while i < len(lines) and not lines[i].strip().upper().startswith("ГЛАВЫ"):
        out.append(lines[i])
        i += 1

    names = []
    if i < len(lines):
        i += 1
        while i < len(lines):
            s = lines[i].strip()
            i += 1
            if not s:
                continue
            s = re.sub(r"^[\d:]{3,9}\s*[-–—]?\s*", "", s)
            if s:
                names.append(s)

    out.append("ГЛАВЫ:")
    for idx, (t, default_name) in enumerate(chapters):
        out.append(f"{format_time_hms(t)} {names[idx] if idx < len(names) else default_name}")
    return "\n".join(out).rstrip()

def make_description(video_path, out_path, api_key, log=None, max_chars=30000, rows=None):
    """Расшифровка -> DeepSeek -> текстовый файл с заголовком, описанием, тегами и главами."""
    if rows is None:
        rows = transcribe_segments(video_path, log)
    if not rows:
        raise RuntimeError("Речь не распознана — отправлять нечего")

    text = "\n".join(f"[{format_time_hms(t)}] {x}" for t, x in rows)
    if len(text) > max_chars:
        text = text[:max_chars - 8000] + "\n...(середина пропущена)...\n" + text[-7000:]

    chapters = read_chapters(video_path)
    if chapters:
        fixed = "\n".join(f"{format_time_hms(t)} {name}" for t, name in chapters)
        if log:
            log(f"[ОПИСАНИЕ] Взял готовые главы из файла таймкодов: {len(chapters)} шт.")
        chapter_task = (
            "Главы уже известны — это реальные границы эпизодов готового ролика. "
            "Придумай каждой короткое название (2-5 слов), порядок и количество не меняй.\n"
            "Вот они:\n" + fixed + "\n"
        )
    else:
        chapter_task = (
            "- Главы: 5-10 штук, формат «ММ:СС Название», первая строго «00:00 ...». "
            "Таймкоды бери из расшифровки, не выдумывай.\n"
        )

    prompt = (
        "Ниже расшифровка готового YouTube-ролика с нарезками стримов Dota 2 "
        "(стример Daxak, канал «Бородка Дахака»).\n\n"
        "Сделай оформление для публикации.\n\n"
        "Требования:\n"
        "- Заголовок: до 90 символов, по-русски, цепляющий, но без обмана.\n"
        "- Описание: 2-3 абзаца по 2-3 предложения, живым языком, без воды и без выдумок.\n"
        "- Хэштеги: 12-15 штук через пробел, по теме Dota 2.\n"
        + chapter_task +
        "\nОтвет строго в таком виде, без пояснений:\n"
        "ЗАГОЛОВОК: ...\n"
        "ОПИСАНИЕ:\n...\n"
        "ХЭШТЕГИ: ...\n"
        "ГЛАВЫ:\n00:00 ...\n\n"
        f"РАСШИФРОВКА:\n{text}"
    )

    if log:
        log("[ОПИСАНИЕ] Отправляю в DeepSeek...")
    answer = deepseek_chat(prompt, api_key,
                           system="Ты редактор YouTube-канала с нарезками Dota 2. Пишешь по-русски, коротко и по делу.")
    answer = (answer or "").strip()
    if not answer:
        raise RuntimeError("DeepSeek вернул пустой ответ")

    if chapters:
        answer = _fix_chapters(answer, chapters)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(answer + "\n")
    if log:
        log(f"[ОПИСАНИЕ] Готово: {os.path.basename(out_path)}")
    return answer

TG_EXAMPLES = (
    "— «Хз чё здесь будет»\n"
    "— «Как по мне новая стрижка даксака это пиздец, почему он не носит старую с длинными волосами?»\n"
    "— «Сегодня дахак играет на стримерском турнире, нарезку ждите завтра, не успею нарезать. Ну или ночью»\n"
    "— «дахак проиграл быстро, ждите нарезку»\n"
    "— «сегодня дахак против стрея в 17:30, нарезку ждите ночью-утром»\n"
    "— «Собрал топ клипы дахака за Октябрь! Приятного просмотра»\n"
)

def deepseek_find_moments(rows, api_key, chunk_sec=480, log=None):
    """Ищет в расшифровке яркие моменты, которых нет в монтаже. Возвращает [(секунды, причина)]."""
    if not rows:
        return []
    picks = []
    n = len(rows)
    i = 0
    while i < n:
        t0 = rows[i][0]
        j = i
        while j < n and rows[j][0] - t0 < chunk_sec:
            j += 1
        block = rows[i:j]
        text = "\n".join(f"[{format_time_hms(t)}] {x}" for t, x in block)
        prompt = (
            "Ниже расшифровка куска стрима Dota 2 с таймкодами.\n"
            "Найди все моменты, которые стоит оставить в нарезке: яркая реакция, шутка, конфликт, "
            "эмоциональный комментарий, что-то смешное или необычное.\n"
            "Без ограничения по количеству — бери всё, что реально заслуживает внимания. "
            "Если таких нет, ответь NONE.\n"
            "Формат каждой строки: ММ:СС - причина в 5-8 слов. Больше ничего не пиши.\n\n"
            + text
        )
        try:
            answer = deepseek_chat(prompt, api_key, max_tokens=1200,
                                   system="Ты монтажёр нарезок Dota 2. Отбираешь только то, что реально интересно зрителю.")
        except Exception as e:
            if log:
                log(f"[ДОБОР] DeepSeek не ответил: {e}")
            break
        for line in (answer or "").splitlines():
            m = re.match(r"\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*[-–—]\s*(.+)", line)
            if m:
                t = parse_time_str(m.group(1))
                if t is None:
                    continue
                base = block[0][0]
                limit = base + chunk_sec + 120
                if not (base - 5 <= t <= limit) and (base + t) <= limit:
                    t = base + t          # модель дала время внутри куска, а не абсолютное
                if base - 5 <= t <= limit:
                    picks.append((t, m.group(2).strip()))
        i = j
    return picks

def make_tg_post(video_path, out_path, api_key, log=None, rows=None, max_chars=20000, context=""):
    """Три варианта поста в Telegram в стиле канала — по тому, что происходит в ролике."""
    if rows is None:
        rows = transcribe_segments(video_path, log)
    if not rows:
        raise RuntimeError("Речь не распознана — писать не о чем")

    text = "\n".join(f"[{format_time_hms(t)}] {x}" for t, x in rows)
    if len(text) > max_chars:
        text = text[:max_chars - 6000] + "\n...(середина пропущена)...\n" + text[-5000:]

    prompt = (
        "Ты ведёшь Telegram-канал «барбер шоп дахака» с нарезками стримов Dota 2 (стример Daxak).\n\n"
        "Так ты обычно пишешь:\n" + TG_EXAMPLES + "\n"
        "Стиль: 1-2 предложения, строчными буквами, живая речь, без эмодзи и хэштегов, "
        "мат допустим, без пафоса и без выдуманных фактов. Часто зовёшь ждать нарезку.\n\n"
        "Составь 3 варианта поста к новому ролику — от спокойного к самому развязному. "
        "Каждый с новой строки, начни с «1) », «2) », «3) ». Больше ничего не пиши.\n\n"
        f"ЧТО ПРОИСХОДИТ В РОЛИКЕ:\n{text}"
    )
    if (context or "").strip():
        prompt += ("\n\nФАКТЫ ОТ АВТОРА (используй их как данность, ничего не додумывай сверх этого):\n"
                   + context.strip())

    if log:
        log("[ТГ] Придумываю посты в стиле канала...")
    answer = deepseek_chat(prompt, api_key,
                           system="Ты автор Telegram-канала с нарезками Dota 2. Пишешь коротко, по-русски, "
                                  "живым языком, как в своих примерах. Без эмодзи.")
    answer = (answer or "").strip()
    if not answer:
        raise RuntimeError("DeepSeek вернул пустой ответ")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(answer + "\n")
    if log:
        log(f"[ТГ] Готово: {os.path.basename(out_path)}")
    return answer

def make_polls(video_path, out_path, api_key, log=None, rows=None, max_chars=20000):
    """Опросы для Telegram с таймингами: где вставить и с какими вариантами."""
    if rows is None:
        rows = transcribe_segments(video_path, log)
    if not rows:
        raise RuntimeError("Речь не распознана — опросы не из чего придумать")

    text = "\n".join(f"[{format_time_hms(t)}] {x}" for t, x in rows)
    if len(text) > max_chars:
        text = text[:max_chars - 6000] + "\n...(середина пропущена)...\n" + text[-5000:]

    prompt = (
        "Ты ведёшь Telegram-канал «барбер шоп дахака» с нарезками Dota 2 (стример Daxak).\n"
        "Придумай 3-5 опросов, которые можно прикрепить к ролику в конкретные моменты.\n"
        "Опрос должен быть про то, что происходит в этот момент: кто затащит, угадай исход, "
        "оцени реакцию, что выберет стример. Место выбирай там, где исход ещё непонятен.\n"
        "Правила: вопрос до 120 символов, вариантов 2-4, каждый до 30 символов, по-русски, "
        "без эмодзи, без выдуманных фактов.\n"
        "Формат строго такой, блоки друг от друга пустой строкой:\n"
        "ММ:СС\n"
        "Вопрос: ...\n"
        "Варианты: первый / второй / третий\n\n"
        f"РАСШИФРОВКА:\n{text}"
    )

    if log:
        log("[ОПРОСЫ] Придумываю опросы по ходу ролика...")
    answer = deepseek_chat(prompt, api_key, max_tokens=900,
                           system="Ты ведёшь Telegram-канал с нарезками Dota 2. Придумываешь короткие живые опросы.")
    answer = (answer or "").strip()
    if not answer:
        raise RuntimeError("DeepSeek вернул пустой ответ")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("ОПРОСЫ ДЛЯ TELEGRAM\n")
        f.write(f"Ролик: {os.path.basename(video_path)}\n\n")
        f.write(answer + "\n")
    if log:
        log(f"[ОПРОСЫ] Готово: {os.path.basename(out_path)}")
    return answer

def make_thumb_prompt(video_path, out_path, api_key, log=None, rows=None, context="", max_chars=16000):
    """Подробный промпт для генерации превью (обложки) по событиям ролика."""
    if rows is None:
        rows = transcribe_segments(video_path, log)
    if not rows:
        raise RuntimeError("Речь не распознана — превью не из чего придумать")

    text = "\n".join(f"[{format_time_hms(t)}] {x}" for t, x in rows)
    if len(text) > max_chars:
        text = text[:max_chars - 5000] + "\n...(середина пропущена)...\n" + text[-4000:]

    prompt = (
        "Ниже расшифровка ролика с нарезками Dota 2 (стример Daxak, канал «Бородка Дахака»).\n"
        "Придумай обложку для YouTube — 16:9, 1280x720.\n"
        "Опирайся только на реальные события из расшифровки: какая игра, какой герой, что случилось, "
        "какая была реакция. Ничего не выдумывай.\n\n"
        "Дай три части:\n"
        "1. НАДПИСЬ — 2-4 слова по-русски, крупно, читаемо с телефона, по сути ролика.\n"
        "2. ИДЕЯ — 1-2 предложения по-русски: что в кадре и почему на это кликнут.\n"
        "3. PROMPT — подробный промпт на английском для генератора картинок, одним абзацем без markdown: "
        "композиция 16:9, кто в кадре и с какой эмоцией, крупный план лица стримера, "
        "игровые элементы (герой, предмет, цифры счёта), фон, свет, цвета, стиль обложки, "
        "место под текст и сам текст. 90-150 слов.\n\n"
        "Формат ответа строго такой, без пояснений:\n"
        "НАДПИСЬ: ...\n"
        "ИДЕЯ: ...\n"
        "PROMPT: ...\n\n"
        f"РАСШИФРОВКА:\n{text}"
    )
    if (context or "").strip():
        prompt += ("\n\nФАКТЫ ОТ АВТОРА (используй как данность):\n" + context.strip())

    if log:
        log("[ПРЕВЬЮ] Придумываю промпт для обложки...")
    answer = deepseek_chat(prompt, api_key, max_tokens=900,
                           system="Ты дизайнер YouTube-обложек для канала с нарезками Dota 2.")
    answer = (answer or "").strip()
    if not answer:
        raise RuntimeError("DeepSeek вернул пустой ответ")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("ПРОМПТ ДЛЯ ПРЕВЬЮ\n")
        f.write(f"Ролик: {os.path.basename(video_path)}\n\n")
        f.write(answer + "\n")
    if log:
        log(f"[ПРЕВЬЮ] Готово: {os.path.basename(out_path)}")
    return answer

# ==================== ГРАФИЧЕСКИЙ ИНТЕРФЕЙС ====================
class UnifiedDotaStudioApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Dota 2 Studio | Монтаж матчей + Реакции/Кейсы + Shorts + Цензор")

        # лог запуска в logs/: после падения или долгого рендера есть что посмотреть
        prune_run_logs()
        self.log_path, self._log_fh = open_run_log("studio")

        # Окно подстраивается под экран (в т.ч. при масштабировании Windows)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        win_w = max(820, min(1080, sw - 40))
        win_h = max(520, min(920, sh - 80))
        pos_x = max(0, (sw - win_w) // 2)
        pos_y = max(0, (sh - win_h) // 3)
        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.minsize(max(700, min(860, sw - 120)), max(420, min(600, sh - 160)))

        self.ffmpeg_bin = find_ffmpeg()
        self.temp_dir_var = tk.StringVar(value=TEMP_DIR)
        self.keep_awake_var = tk.BooleanVar(value=True)
        self.react_fragment_rows = []

        self.setup_ui()
        self.load_settings()

        if getattr(self, "log_path", None):
            self.log(f"[СИСТЕМА] Лог этого запуска: {self.log_path}")

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def setup_ui(self):
        style = ttk.Style()
        # тёмная тема, если установлен sv-ttk; иначе — прежний вид
        try:
            import sv_ttk
            sv_ttk.set_theme("dark")
            style = ttk.Style()
        except Exception:
            style.theme_use("clam")
        try:
            self.root.configure(bg=style.lookup("TFrame", "background") or "#1f1f1f")
        except Exception:
            pass

        # Вкладки занимают всё свободное место, консоль — фиксированную высоту снизу
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=(6, 4))

        self.tab_cutter = self._add_scrollable_tab(" 1 · Монтаж ")
        self.tab_react = self._add_scrollable_tab(" 2 · Реакции ")
        self.tab_clips = self._add_scrollable_tab(" 3 · Клипы ")
        self.tab_shorts = self._add_scrollable_tab(" 4 · Shorts ")
        self.tab_censor = self._add_scrollable_tab(" 5 · Цензура ")
        self.tab_overlay = self._add_scrollable_tab(" 6 · Баннер ")
        self.tab_ads = self._add_scrollable_tab(" 7 · Реклама ")
        self.tab_desc = self._add_scrollable_tab(" 8 · Описание ")
        self.tab_chat_json = self._add_scrollable_tab(" 9 · Чат (JSON) ")

        self.build_cutter_tab()
        self.build_react_tab()
        self.build_clips_tab()
        self.build_shorts_tab()
        self.build_censor_tab()
        self.build_overlay_tab()
        self.build_ad_tab()
        self.build_desc_tab()
        self.build_chat_json_tab()

        self.root.bind_all("<MouseWheel>", self._on_mousewheel)

        bottom_frame = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        bottom_frame.pack(fill=tk.X, expand=False)

        temp_row = ttk.Frame(bottom_frame)
        temp_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(temp_row, text="Временные файлы:").pack(side=tk.LEFT)
        self.temp_dir_entry = ttk.Entry(temp_row, textvariable=self.temp_dir_var)
        self.temp_dir_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(temp_row, text="Выбрать...", command=self.browse_temp_dir).pack(side=tk.LEFT)
        ttk.Button(temp_row, text="Открыть", command=self.open_temp_dir).pack(side=tk.LEFT, padx=(5, 0))

        awake_row = ttk.Frame(bottom_frame)
        awake_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Checkbutton(awake_row, text="Не давать ПК уснуть во время рендера",
                        variable=self.keep_awake_var).pack(side=tk.LEFT)
        ttk.Label(awake_row, text="(экран может гаснуть, рендер продолжится)",
                  font=("Arial", 8, "italic")).pack(side=tk.LEFT, padx=(8, 0))

        prog_meta = ttk.Frame(bottom_frame)
        prog_meta.pack(fill=tk.X, pady=(0, 2))
        self.status_lbl = ttk.Label(prog_meta, text="Готов к работе", font=("Segoe UI", 9, "bold"))
        self.status_lbl.pack(side=tk.LEFT)
        self.eta_lbl = ttk.Label(prog_meta, text="", font=("Segoe UI", 9))
        self.eta_lbl.pack(side=tk.RIGHT)

        prog_row = ttk.Frame(bottom_frame)
        prog_row.pack(fill=tk.X, pady=(0, 4))
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(prog_row, mode='determinate', maximum=100.0, variable=self.progress_var)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.btn_stop = ttk.Button(prog_row, text="⏹ Стоп", width=10,
                                   command=self.stop_current_task, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(6, 0))

        log_frame = ttk.LabelFrame(bottom_frame, text=" Консоль событий ", padding="4")
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_text = scrolledtext.ScrolledText(
            log_frame, wrap=tk.WORD, bg="#1e1e1e", fg="#00ff66",
            font=("Consolas", 10), insertbackground="white", height=7
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

        self._log_queue = queue.Queue()
        self._progress_lock = threading.Lock()
        self._pending_progress = None
        self._ui_alive = True
        self._ui_pump()

        self.log("[СИСТЕМА] Программа готова к работе.")
        self.log(f"[СИСТЕМА] Временные файлы: {TEMP_DIR}")
        threading.Thread(target=self._report_gpu_mode, daemon=True).start()

    def _add_scrollable_tab(self, text):
        """Вкладка с вертикальной прокруткой, чтобы всё влезало на маленьком экране."""
        outer = ttk.Frame(self.notebook)
        bg = ttk.Style().lookup("TFrame", "background") or "#dcdad5"
        canvas = tk.Canvas(outer, highlightthickness=0, bd=0, background=bg)
        vbar = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vbar.pack(side=tk.RIGHT, fill=tk.Y)

        inner = ttk.Frame(canvas, padding="8")
        inner._scroll_canvas = canvas
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        last_sz = [0, 0]
        def _on_inner_cfg(e):
            if e.width != last_sz[0] or e.height != last_sz[1]:
                last_sz[0], last_sz[1] = e.width, e.height
                canvas.configure(scrollregion=(0, 0, e.width, e.height))
        inner.bind("<Configure>", _on_inner_cfg)
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        self.notebook.add(outer, text=text)
        return inner

    def _on_mousewheel(self, event):
        w = getattr(event, "widget", None)
        # Не перехватываем прокрутку внутри текстовых полей и списков
        if isinstance(w, (tk.Text, tk.Listbox)):
            return
        cur = w
        while cur is not None:
            canvas = getattr(cur, "_scroll_canvas", None)
            if canvas is not None:
                canvas.yview_scroll(-3 if event.delta > 0 else 3, "units")
                return "break"
            cur = getattr(cur, "master", None)
        try:
            cur = self.root.winfo_containing(event.x_root, event.y_root)
            while cur is not None:
                canvas = getattr(cur, "_scroll_canvas", None)
                if canvas is not None:
                    canvas.yview_scroll(-3 if event.delta > 0 else 3, "units")
                    return "break"
                cur = getattr(cur, "master", None)
        except Exception:
            pass

    def browse_temp_dir(self):
        cur = self.temp_dir_var.get().strip() or TEMP_DIR
        d = filedialog.askdirectory(title="Папка для временных файлов",
                                    initialdir=cur if os.path.isdir(cur) else None)
        if d:
            self.apply_temp_dir(d)

    def apply_temp_dir(self, d):
        global TEMP_DIR
        d = os.path.normpath(d)
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, f".probe_{os.getpid()}")
            with open(probe, "w", encoding="utf-8") as pf:
                pf.write("ok")
            os.remove(probe)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось использовать папку:\n{d}\n\n{e}")
            return
        TEMP_DIR = d
        tempfile.tempdir = d
        self.temp_dir_var.set(d)
        self.save_settings()
        self.log(f"[СИСТЕМА] Временные файлы теперь в: {d}")

    def open_temp_dir(self):
        d = self.temp_dir_var.get().strip() or TEMP_DIR
        try:
            os.makedirs(d, exist_ok=True)
            os.startfile(d)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def _report_gpu_mode(self):
        if use_qsv(self.ffmpeg_bin):
            self.log("[СИСТЕМА] Кодирование: Intel Quick Sync (GPU) — CPU разгружен.")
        else:
            self.log("[СИСТЕМА] Кодирование: CPU (libx264). QSV недоступен или отключён (use_gpu_qsv=false).")

    # ---------------- СОХРАНЕНИЕ И ВОССТАНОВЛЕНИЕ НАСТРОЕК ----------------
    def save_settings(self):
        react_frags = []
        for r in getattr(self, 'react_fragment_rows', []):
            react_frags.append({
                "start": r['start_entry'].get().strip(),
                "end": r['end_entry'].get().strip()
            })

        def _get(attr, default=""):
            w = getattr(self, attr, None)
            if w is None:
                return default
            if hasattr(w, 'get'):
                return w.get()
            return default

        config = {
            "temp_dir": self.temp_dir_var.get() if hasattr(self, "temp_dir_var") else TEMP_DIR,
            "keep_awake": bool(self.keep_awake_var.get()) if hasattr(self, "keep_awake_var") else True,
            "use_gpu_qsv": bool(_config_value("use_gpu_qsv", True)),
            "cut_input": _get("cut_input_entry"),
            "cut_chat_vid": _get("cut_chat_vid_entry"),
            "cut_chat_json": _get("cut_chat_json_entry"),
            "cut_output": _get("cut_output_entry"),
            "use_chat": _get("use_chat_var", True),
            "chat_x": _get("cut_chat_x_entry", "35"),
            "chat_y": _get("cut_chat_y_entry", "240"),
            "chat_w": _get("cut_chat_w_entry", "340"),
            "chat_h": _get("cut_chat_h_entry", "550"),
            "use_overlay": _get("use_overlay_var", True),
            "overlay_file": _get("overlay_file_entry"),
            "use_blur": _get("use_blur_var", False),
            "cut_blur_zones": [list(z) for z in getattr(self, "cut_blur_zones", [])],
            "legacy_cutter_mode": _get("legacy_cutter_mode_var", True),
            "tg_full_maps": _get("tg_full_maps_var", False),
            "tg_full_limit": _get("tg_full_limit_var", "2 ГБ"),
            "cut_x": _get("cut_x_entry", "1580"),
            "cut_y": _get("cut_y_entry", "30"),
            "cut_w": _get("cut_w_entry", "290"),
            "cut_h": _get("cut_h_entry", "70"),
            "swears_file": _get("swears_file_entry"),
            "series_mode": _get("series_mode_var", "series"),
            "start_time": _get("start_time_entry", "00:00:00"),
            "end_time": _get("end_time_entry", ""),
            "m1_s": _get("m1_s", "00:25:00"), "m1_e": _get("m1_e", "01:15:00"),
            "m2_s": _get("m2_s", "01:40:00"), "m2_e": _get("m2_e", "02:35:00"),
            "m3_s": _get("m3_s", "03:00:00"), "m3_e": _get("m3_e", "03:55:00"),
            "m4_s": _get("m4_s", "04:20:00"), "m4_e": _get("m4_e", "05:15:00"),
            "m5_s": _get("m5_s", "05:40:00"), "m5_e": _get("m5_e", "06:35:00"),
            "draft_min": [sp.get() for sp in getattr(self, "draft_min_spins", [])],
            "cut_duration": _get("cut_slider", 120),
            "keep_teaser": _get("keep_teaser_var", True),
            "keep_intro": _get("keep_intro_var", True),
            "keep_outro": _get("keep_outro_var", True),
            "keep_kills": _get("keep_kills_var", True),
            "smart_fill": _get("smart_fill_var", False),
            "teaser_cam": _get("teaser_cam_var", False),
            "teaser_cam_x": _get("teaser_cam_x", "1520"),
            "teaser_cam_y": _get("teaser_cam_y", "720"),
            "teaser_cam_w": _get("teaser_cam_w", "400"),
            "teaser_cam_h": _get("teaser_cam_h", "300"),
            "smooth_cuts": _get("smooth_cuts_var", True),
            "censor_after_cut": _get("censor_after_cut_var", True),
            "audio_delay": _get("audio_delay_spin", "0"),
            "custom_intro": _get("custom_intro_var", False),
            "custom_intro_file": _get("custom_intro_entry"),
            "ad_cut_on": _get("ad_cut_var", False),
            "ad_cut_file": _get("ad_cut_entry"),
            "ad_cut_time": _get("ad_cut_time_entry", "01:00"),
            "ad_src": _get("ad_src_entry"),
            "ad_file": _get("ad_file_entry"),
            "ad_out": _get("ad_out_entry"),
            "ad_time": _get("ad_time_entry", "01:00"),
            "desc_video": _get("desc_video_entry"),
            "desc_out": _get("desc_out_entry"),
            "deepseek_key": _protect_secret(_get("deepseek_key_entry")),
            "desc_context": _get("desc_context_entry"),
            "chat_json_in": _get("chat_json_in_entry"),
            "chat_json_out": _get("chat_json_out_entry"),
            "chat_json_w": _get("chat_json_w_entry", "400"),
            "chat_json_h": _get("chat_json_h_entry", "650"),
            "chat_json_font": _get("chat_json_font_entry", "20"),
            "chat_json_fps": _get("chat_json_fps_var", "15"),
            "chat_json_emotes": _get("chat_json_emotes_var", True),
            "chat_json_anim": _get("chat_json_anim_var", True),
            "chat_json_outline": _get("chat_json_outline_var", True),
            "chat_json_autofill": _get("chat_json_autofill_var", True),
            "desc_do_yt": _get("desc_do_yt", True),
            "desc_do_tg": _get("desc_do_tg", True),
            "desc_do_polls": _get("desc_do_polls", True),
            "desc_do_thumb": _get("desc_do_thumb", True),

            # Реакции
            "react_input": _get("react_input_entry"),
            "react_chat_vid": _get("react_chat_vid_entry"),
            "react_output": _get("react_output_entry"),
            "react_use_chat": _get("react_use_chat_var", True),
            "react_chat_x": _get("react_chat_x_entry", "35"),
            "react_chat_y": _get("react_chat_y_entry", "240"),
            "react_chat_w": _get("react_chat_w_entry", "340"),
            "react_chat_h": _get("react_chat_h_entry", "550"),
            "react_use_overlay": _get("react_use_overlay_var", True),
            "react_overlay_file": _get("react_overlay_file_entry"),
            "react_x": _get("react_x_entry", "1580"),
            "react_y": _get("react_y_entry", "30"),
            "react_w": _get("react_w_entry", "290"),
            "react_h": _get("react_h_entry", "70"),
            "react_fragments": react_frags,
            "react_mode": _get("react_mode_combo", "🎬 Реакция на видео (100% сохранение видео без пропусков)"),
            "react_cut_donations": _get("react_cut_donations_var", True),
            "react_max_pause": _get("react_max_pause_spin", "10"),

            # Клипы
            "clips_channel": _get("clips_channel_entry", "daxak"),
            "clips_period": _get("clips_period_combo", "За месяц (30 дней)"),
            "clips_count": _get("clips_count_spin", "15"),
            "clips_out": _get("clips_out_entry"),
            "clips_titles": _get("clips_titles_var", True),
            "clips_title_anim": _get("clips_title_anim_combo", CLIP_TITLE_ANIMS[0]),
            "clips_fade": _get("clips_fade_var", True),
            "clips_censor": _get("clips_censor_var", True),
            "clips_swears": _get("clips_swears_entry"),
            "clips_overlay": _get("clips_overlay_var", True),
            "clips_blur_manual": _get("clips_blur_manual_var", False),
            "clips_blur_x": _get("clips_blur_x_entry", "1520"),
            "clips_blur_y": _get("clips_blur_y_entry", "25"),
            "clips_blur_w": _get("clips_blur_w_entry", "360"),
            "clips_blur_h": _get("clips_blur_h_entry", "95"),
            "clips_blur2_on": _get("clips_blur2_var", False),
            "clips_blur2_x": _get("clips_blur2_x_entry", "40"),
            "clips_blur2_y": _get("clips_blur2_y_entry", "940"),
            "clips_blur2_w": _get("clips_blur2_w_entry", "320"),
            "clips_blur2_h": _get("clips_blur2_h_entry", "90"),
            "clips_blur_ref_w": getattr(self, "clips_blur_ref_w", 1920),
            "clips_blur_ref_h": getattr(self, "clips_blur_ref_h", 1080),
            "clips_png": _get("clips_png_entry"),

            # Shorts
            "shorts_input": _get("shorts_input_entry"),
            "shorts_out_dir": _get("shorts_out_dir_entry"),
            "shorts_cam_x": _get("shorts_cam_x", "1520"),
            "shorts_cam_y": _get("shorts_cam_y", "720"),
            "shorts_cam_w": _get("shorts_cam_w", "400"),
            "shorts_cam_h": _get("shorts_cam_h", "300"),
            "shorts_cam2_on": _get("shorts_cam2_var", False),
            "shorts_cam2_x": _get("shorts_cam2_x", "0"),
            "shorts_cam2_y": _get("shorts_cam2_y", "720"),
            "shorts_cam2_w": _get("shorts_cam2_w", "400"),
            "shorts_cam2_h": _get("shorts_cam2_h", "300"),
            "shorts_count": _get("shorts_count_spin", "5"),
            "shorts_duration": _get("shorts_dur_slider", 30),
            "shorts_censor": _get("shorts_censor_var", True),
            "shorts_swears": _get("shorts_swears_entry"),
            "shorts_ad": _get("shorts_ad_var", False),
            "shorts_ad_file": _get("shorts_ad_entry"),
            "shorts_smart": _get("shorts_smart_var", False),

            # Цензор / Оверлей
            "censor_input": _get("censor_input_entry"),
            "censor_output": _get("censor_output_entry"),
            "censor_swears": _get("censor_swears_entry"),
            "single_vid": _get("single_vid_entry"),
            "single_out": _get("single_out_entry"),
            "single_overlay_file": _get("single_overlay_file_entry"),
            "single_x": _get("single_x_entry", "1580"),
            "single_y": _get("single_y_entry", "30"),
            "single_w": _get("single_w_entry", "290"),
            "single_h": _get("single_h_entry", "70"),
        }
        try:
            tmp_cfg = CONFIG_FILE + ".tmp"
            with open(tmp_cfg, "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=4)
            os.replace(tmp_cfg, CONFIG_FILE)
        except Exception as e:
            self.log(f"[СИСТЕМА] Ошибка при сохранении настроек: {e}")

    def load_settings(self):
        def _set_entry(attr, val):
            w = getattr(self, attr, None)
            if w is not None and val is not None:
                w.delete(0, tk.END)
                w.insert(0, str(val))

        if not os.path.exists(CONFIG_FILE):
            def_swears = find_default_swears_file()
            if def_swears:
                for a in ["swears_file_entry", "censor_swears_entry", "clips_swears_entry", "shorts_swears_entry"]:
                    _set_entry(a, def_swears)
            def_ovl = find_default_overlay_image()
            if def_ovl:
                for a in ["overlay_file_entry", "react_overlay_file_entry", "clips_png_entry", "single_overlay_file_entry"]:
                    _set_entry(a, def_ovl)
            if not self.react_fragment_rows:
                self.add_react_fragment("00:00:00", "")
            return

        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                c = json.load(f)

            _set_entry("cut_input_entry", c.get("cut_input", ""))
            _set_entry("cut_chat_vid_entry", c.get("cut_chat_vid", ""))
            _set_entry("cut_chat_json_entry", c.get("cut_chat_json", ""))
            _set_entry("cut_output_entry", c.get("cut_output", ""))
            if hasattr(self, 'use_chat_var'): self.use_chat_var.set(c.get("use_chat", True))
            _set_entry("cut_chat_x_entry", c.get("chat_x", "35"))
            _set_entry("cut_chat_y_entry", c.get("chat_y", "240"))
            _set_entry("cut_chat_w_entry", c.get("chat_w", "340"))
            _set_entry("cut_chat_h_entry", c.get("chat_h", "550"))
            if hasattr(self, 'use_overlay_var'): self.use_overlay_var.set(c.get("use_overlay", True))
            if hasattr(self, 'use_blur_var'): self.use_blur_var.set(c.get("use_blur", False))
            if hasattr(self, 'cut_blur_zones'):
                raw_zones = c.get("cut_blur_zones", [])
                self.cut_blur_zones = [
                    [int(z[0]), int(z[1]), int(z[2]), int(z[3])]
                    for z in raw_zones if isinstance(z, (list, tuple)) and len(z) == 4
                ]
                self._refresh_cut_blur_listbox()
            _set_entry("overlay_file_entry", c.get("overlay_file", find_default_overlay_image()))
            _set_entry("cut_x_entry", c.get("cut_x", "1580"))
            _set_entry("cut_y_entry", c.get("cut_y", "30"))
            _set_entry("cut_w_entry", c.get("cut_w", "290"))
            _set_entry("cut_h_entry", c.get("cut_h", "70"))
            _set_entry("swears_file_entry", c.get("swears_file", find_default_swears_file()))
            if hasattr(self, 'series_mode_var'):
                self.series_mode_var.set(c.get("series_mode", "series"))
                self.toggle_mode_view()
            _set_entry("start_time_entry", c.get("start_time", "00:00:00"))
            _set_entry("end_time_entry", c.get("end_time", ""))
            _set_entry("m1_s", c.get("m1_s", "00:25:00")); _set_entry("m1_e", c.get("m1_e", "01:15:00"))
            _set_entry("m2_s", c.get("m2_s", "01:40:00")); _set_entry("m2_e", c.get("m2_e", "02:35:00"))
            _set_entry("m3_s", c.get("m3_s", "03:00:00")); _set_entry("m3_e", c.get("m3_e", "03:55:00"))
            _set_entry("m4_s", c.get("m4_s", "04:20:00")); _set_entry("m4_e", c.get("m4_e", "05:15:00"))
            _set_entry("m5_s", c.get("m5_s", "05:40:00")); _set_entry("m5_e", c.get("m5_e", "06:35:00"))
            _draft_mins = c.get("draft_min")
            if _draft_mins and hasattr(self, "draft_min_spins"):
                for _sp, _v in zip(self.draft_min_spins, _draft_mins):
                    try: _sp.set(str(_v))
                    except Exception: pass
            
            dur = c.get("cut_duration", 120)
            if hasattr(self, 'cut_slider'):
                self.cut_slider.set(dur)
                self.on_cut_slider(dur)
            
            if hasattr(self, 'keep_teaser_var'): self.keep_teaser_var.set(c.get("keep_teaser", True))
            if hasattr(self, 'keep_intro_var'): self.keep_intro_var.set(c.get("keep_intro", True))
            if hasattr(self, 'keep_outro_var'): self.keep_outro_var.set(c.get("keep_outro", True))
            if hasattr(self, 'keep_kills_var'): self.keep_kills_var.set(c.get("keep_kills", True))
            if hasattr(self, 'smart_fill_var'): self.smart_fill_var.set(c.get("smart_fill", False))
            if hasattr(self, 'teaser_cam_var'): self.teaser_cam_var.set(c.get("teaser_cam", False))
            _set_entry("teaser_cam_x", c.get("teaser_cam_x", "1520"))
            _set_entry("teaser_cam_y", c.get("teaser_cam_y", "720"))
            _set_entry("teaser_cam_w", c.get("teaser_cam_w", "400"))
            _set_entry("teaser_cam_h", c.get("teaser_cam_h", "300"))
            if hasattr(self, 'legacy_cutter_mode_var'): self.legacy_cutter_mode_var.set(c.get("legacy_cutter_mode", True))
            if hasattr(self, 'tg_full_maps_var'): self.tg_full_maps_var.set(c.get("tg_full_maps", False))
            if hasattr(self, 'tg_full_limit_var'): self.tg_full_limit_var.set(c.get("tg_full_limit", "2 ГБ"))
            if hasattr(self, 'smooth_cuts_var'): self.smooth_cuts_var.set(c.get("smooth_cuts", True))
            if hasattr(self, 'censor_after_cut_var'): self.censor_after_cut_var.set(c.get("censor_after_cut", True))
            _set_entry("audio_delay_spin", c.get("audio_delay", "0"))
            if hasattr(self, 'custom_intro_var'): self.custom_intro_var.set(c.get("custom_intro", False))
            _set_entry("custom_intro_entry", c.get("custom_intro_file", ""))
            if hasattr(self, 'ad_cut_var'): self.ad_cut_var.set(c.get("ad_cut_on", False))
            _set_entry("ad_cut_entry", c.get("ad_cut_file", ""))
            _set_entry("ad_cut_time_entry", c.get("ad_cut_time", "01:00"))
            _set_entry("ad_src_entry", c.get("ad_src", ""))
            _set_entry("ad_file_entry", c.get("ad_file", ""))
            _set_entry("ad_out_entry", c.get("ad_out", ""))
            _set_entry("ad_time_entry", c.get("ad_time", "01:00.000"))
            if hasattr(self, "ad_time_hint"):
                self._update_ad_time_hint()
            _set_entry("desc_video_entry", c.get("desc_video", ""))
            _set_entry("desc_out_entry", c.get("desc_out", ""))
            _set_entry("deepseek_key_entry", _unprotect_secret(c.get("deepseek_key", "")))
            _set_entry("desc_context_entry", c.get("desc_context", ""))
            _set_entry("chat_json_in_entry", c.get("chat_json_in", ""))
            _set_entry("chat_json_out_entry", c.get("chat_json_out", ""))
            _set_entry("chat_json_w_entry", c.get("chat_json_w", "400"))
            _set_entry("chat_json_h_entry", c.get("chat_json_h", "650"))
            _set_entry("chat_json_font_entry", c.get("chat_json_font", "20"))
            if hasattr(self, "chat_json_fps_var"): self.chat_json_fps_var.set(str(c.get("chat_json_fps", "15")))
            if hasattr(self, "chat_json_emotes_var"): self.chat_json_emotes_var.set(c.get("chat_json_emotes", True))
            if hasattr(self, "chat_json_anim_var"): self.chat_json_anim_var.set(c.get("chat_json_anim", True))
            if hasattr(self, "chat_json_outline_var"): self.chat_json_outline_var.set(c.get("chat_json_outline", True))
            if hasattr(self, "chat_json_autofill_var"): self.chat_json_autofill_var.set(c.get("chat_json_autofill", True))
            if hasattr(self, 'desc_do_yt'): self.desc_do_yt.set(c.get("desc_do_yt", True))
            if hasattr(self, 'desc_do_tg'): self.desc_do_tg.set(c.get("desc_do_tg", True))
            if hasattr(self, 'desc_do_polls'): self.desc_do_polls.set(c.get("desc_do_polls", True))
            if hasattr(self, 'desc_do_thumb'): self.desc_do_thumb.set(c.get("desc_do_thumb", True))

            _t = str(c.get("temp_dir", "") or "").strip()
            if _t and os.path.isdir(_t) and hasattr(self, "temp_dir_var"):
                self.temp_dir_var.set(os.path.normpath(_t))
            if hasattr(self, "keep_awake_var"):
                self.keep_awake_var.set(c.get("keep_awake", True))

            # Реакции
            _set_entry("react_input_entry", c.get("react_input", ""))
            _set_entry("react_chat_vid_entry", c.get("react_chat_vid", ""))
            _set_entry("react_output_entry", c.get("react_output", ""))
            if hasattr(self, 'react_use_chat_var'): self.react_use_chat_var.set(c.get("react_use_chat", True))
            _set_entry("react_chat_x_entry", c.get("react_chat_x", c.get("chat_x", "35")))
            _set_entry("react_chat_y_entry", c.get("react_chat_y", c.get("chat_y", "240")))
            _set_entry("react_chat_w_entry", c.get("react_chat_w", c.get("chat_w", "340")))
            _set_entry("react_chat_h_entry", c.get("react_chat_h", c.get("chat_h", "550")))
            if hasattr(self, 'react_use_overlay_var'): self.react_use_overlay_var.set(c.get("react_use_overlay", True))
            _set_entry("react_overlay_file_entry", c.get("react_overlay_file", find_default_overlay_image()))
            _set_entry("react_x_entry", c.get("react_x", "1580"))
            _set_entry("react_y_entry", c.get("react_y", "30"))
            _set_entry("react_w_entry", c.get("react_w", "290"))
            _set_entry("react_h_entry", c.get("react_h", "70"))
            if hasattr(self, 'react_mode_combo') and c.get("react_mode"):
                self.react_mode_combo.set(c["react_mode"])
            if hasattr(self, 'react_cut_donations_var'):
                self.react_cut_donations_var.set(c.get("react_cut_donations", True))
            _set_entry("react_max_pause_spin", c.get("react_max_pause", "10"))

            for row in list(self.react_fragment_rows):
                self.remove_react_fragment(row)

            saved_frags = c.get("react_fragments", [])
            if saved_frags:
                for item in saved_frags:
                    self.add_react_fragment(item.get("start", "00:00:00"), item.get("end", ""))
            else:
                self.add_react_fragment("00:00:00", "")

            # Клипы
            _set_entry("clips_channel_entry", c.get("clips_channel", "daxak"))
            if hasattr(self, 'clips_period_combo') and c.get("clips_period"):
                self.clips_period_combo.set(c["clips_period"])
            _set_entry("clips_count_spin", c.get("clips_count", "15"))
            _set_entry("clips_out_entry", c.get("clips_out", os.path.abspath("DAXAK_TOP_CLIPS_MONTH.mp4")))
            if hasattr(self, 'clips_titles_var'): self.clips_titles_var.set(c.get("clips_titles", True))
            if hasattr(self, 'clips_title_anim_combo') and c.get("clips_title_anim") in CLIP_TITLE_ANIMS:
                self.clips_title_anim_combo.set(c["clips_title_anim"])
            if hasattr(self, 'clips_fade_var'): self.clips_fade_var.set(c.get("clips_fade", True))
            if hasattr(self, 'clips_censor_var'): self.clips_censor_var.set(c.get("clips_censor", True))
            _set_entry("clips_swears_entry", c.get("clips_swears", find_default_swears_file()))
            if hasattr(self, 'clips_overlay_var'): self.clips_overlay_var.set(c.get("clips_overlay", True))
            if hasattr(self, 'clips_blur_manual_var'): self.clips_blur_manual_var.set(c.get("clips_blur_manual", False))
            _set_entry("clips_blur_x_entry", c.get("clips_blur_x", "1520"))
            _set_entry("clips_blur_y_entry", c.get("clips_blur_y", "25"))
            _set_entry("clips_blur_w_entry", c.get("clips_blur_w", "360"))
            _set_entry("clips_blur_h_entry", c.get("clips_blur_h", "95"))
            if hasattr(self, 'clips_blur2_var'): self.clips_blur2_var.set(c.get("clips_blur2_on", False))
            _set_entry("clips_blur2_x_entry", c.get("clips_blur2_x", "40"))
            _set_entry("clips_blur2_y_entry", c.get("clips_blur2_y", "940"))
            _set_entry("clips_blur2_w_entry", c.get("clips_blur2_w", "320"))
            _set_entry("clips_blur2_h_entry", c.get("clips_blur2_h", "90"))
            self.clips_blur_ref_w = int(c.get("clips_blur_ref_w", 1920) or 1920)
            self.clips_blur_ref_h = int(c.get("clips_blur_ref_h", 1080) or 1080)
            _set_entry("clips_png_entry", c.get("clips_png", find_default_overlay_image()))

            # Shorts
            _set_entry("shorts_input_entry", c.get("shorts_input", ""))
            _set_entry("shorts_out_dir_entry", c.get("shorts_out_dir", os.path.abspath("Shorts_Result")))
            _set_entry("shorts_cam_x", c.get("shorts_cam_x", "1520"))
            _set_entry("shorts_cam_y", c.get("shorts_cam_y", "720"))
            _set_entry("shorts_cam_w", c.get("shorts_cam_w", "400"))
            _set_entry("shorts_cam_h", c.get("shorts_cam_h", "300"))
            if hasattr(self, 'shorts_cam2_var'): self.shorts_cam2_var.set(c.get("shorts_cam2_on", False))
            _set_entry("shorts_cam2_x", c.get("shorts_cam2_x", "0"))
            _set_entry("shorts_cam2_y", c.get("shorts_cam2_y", "720"))
            _set_entry("shorts_cam2_w", c.get("shorts_cam2_w", "400"))
            _set_entry("shorts_cam2_h", c.get("shorts_cam2_h", "300"))
            _set_entry("shorts_count_spin", c.get("shorts_count", "5"))
            s_dur = c.get("shorts_duration", 30)
            if hasattr(self, 'shorts_dur_slider'):
                self.shorts_dur_slider.set(s_dur)
                self.on_shorts_slider(s_dur)
            if hasattr(self, 'shorts_censor_var'): self.shorts_censor_var.set(c.get("shorts_censor", True))
            _set_entry("shorts_swears_entry", c.get("shorts_swears", find_default_swears_file()))
            if hasattr(self, 'shorts_ad_var'): self.shorts_ad_var.set(c.get("shorts_ad", False))
            _set_entry("shorts_ad_entry", c.get("shorts_ad_file", ""))
            if hasattr(self, 'shorts_smart_var'): self.shorts_smart_var.set(c.get("shorts_smart", False))

            # Цензор / Оверлей
            _set_entry("censor_input_entry", c.get("censor_input", ""))
            _set_entry("censor_output_entry", c.get("censor_output", ""))
            _set_entry("censor_swears_entry", c.get("censor_swears", find_default_swears_file()))

            _set_entry("single_vid_entry", c.get("single_vid", ""))
            _set_entry("single_out_entry", c.get("single_out", ""))
            _set_entry("single_overlay_file_entry", c.get("single_overlay_file", find_default_overlay_image()))
            _set_entry("single_x_entry", c.get("single_x", "1580"))
            _set_entry("single_y_entry", c.get("single_y", "30"))
            _set_entry("single_w_entry", c.get("single_w", "290"))
            _set_entry("single_h_entry", c.get("single_h", "70"))

            self.log("[СИСТЕМА] Настройки успешно загружены.")
        except Exception as e:
            self.log(f"[СИСТЕМА] Ошибка чтения studio_config.json: {e}")

    def on_close(self):
        self._ui_alive = False
        self.save_settings()
        try:
            if getattr(self, "_log_fh", None) is not None:
                self._log_fh.close()
                self._log_fh = None
        except Exception:
            pass
        self.root.destroy()

    # ---------------- ВКЛАДКА 1: МОНТАЖ МАТЧА ----------------
    def build_cutter_tab(self):
        f_box = ttk.LabelFrame(self.tab_cutter, text=" 1. Исходные файлы ", padding="6")
        f_box.pack(fill=tk.X, pady=3)

        ttk.Label(f_box, text="Исходный VOD:").grid(row=0, column=0, sticky=tk.W)
        self.cut_input_entry = ttk.Entry(f_box, width=58)
        self.cut_input_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_cut_input).grid(row=0, column=2)

        ttk.Label(f_box, text="Видео чата (опционально):").grid(row=1, column=0, sticky=tk.W)
        self.cut_chat_vid_entry = ttk.Entry(f_box, width=58)
        self.cut_chat_vid_entry.grid(row=1, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_cut_chat_vid).grid(row=1, column=2)

        ttk.Label(f_box, text="JSON чата (хайп-поиск, опц.):").grid(row=2, column=0, sticky=tk.W)
        self.cut_chat_json_entry = ttk.Entry(f_box, width=58)
        self.cut_chat_json_entry.grid(row=2, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_cut_chat_json).grid(row=2, column=2)

        ttk.Label(f_box, text="Сохранить как:").grid(row=3, column=0, sticky=tk.W)
        self.cut_output_entry = ttk.Entry(f_box, width=58)
        self.cut_output_entry.grid(row=3, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_cut_output).grid(row=3, column=2)
        f_box.columnconfigure(1, weight=1)

        chat_box = ttk.LabelFrame(self.tab_cutter, text=" 2. Позиция чата Twitch на экране ", padding="6")
        chat_box.pack(fill=tk.X, pady=3)

        ch_r = ttk.Frame(chat_box)
        ch_r.pack(fill=tk.X, pady=2)
        self.use_chat_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ch_r, text="Накладывать чат", variable=self.use_chat_var).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(ch_r, text="🔍 Указать положение на кадре (мышкой)", command=lambda: self.open_interactive_chat_selector(is_react=False)).pack(side=tk.LEFT, padx=(0, 15))

        ttk.Label(ch_r, text="X:").pack(side=tk.LEFT)
        self.cut_chat_x_entry = ttk.Entry(ch_r, width=5); self.cut_chat_x_entry.insert(0, "35"); self.cut_chat_x_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(ch_r, text="Y:").pack(side=tk.LEFT)
        self.cut_chat_y_entry = ttk.Entry(ch_r, width=5); self.cut_chat_y_entry.insert(0, "240"); self.cut_chat_y_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(ch_r, text="W:").pack(side=tk.LEFT)
        self.cut_chat_w_entry = ttk.Entry(ch_r, width=5); self.cut_chat_w_entry.insert(0, "340"); self.cut_chat_w_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(ch_r, text="H:").pack(side=tk.LEFT)
        self.cut_chat_h_entry = ttk.Entry(ch_r, width=5); self.cut_chat_h_entry.insert(0, "550"); self.cut_chat_h_entry.pack(side=tk.LEFT, padx=(2, 10))

        banner_box = ttk.LabelFrame(self.tab_cutter, text=" 3. Закрытие баннера FONBET картинкой (1.5x) ", padding="6")
        banner_box.pack(fill=tk.X, pady=3)

        b_top = ttk.Frame(banner_box)
        b_top.pack(fill=tk.X, pady=2)
        self.use_overlay_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(b_top, text="Закрывать баннер (увеличение 1.5x)", variable=self.use_overlay_var).pack(side=tk.LEFT)

        b_file = ttk.Frame(banner_box)
        b_file.pack(fill=tk.X, pady=2)
        ttk.Label(b_file, text="Файл PNG:").pack(side=tk.LEFT)
        self.overlay_file_entry = ttk.Entry(b_file, width=48)
        self.overlay_file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Button(b_file, text="Обзор...", command=self.browse_overlay_file).pack(side=tk.LEFT)

        b_detect_row = ttk.Frame(banner_box)
        b_detect_row.pack(fill=tk.X, pady=3)
        ttk.Button(b_detect_row, text="🔍 Указать баннер мышкой", command=lambda: self.open_interactive_detector(self.cut_input_entry.get())).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(b_detect_row, text="X:").pack(side=tk.LEFT)
        self.cut_x_entry = ttk.Entry(b_detect_row, width=5); self.cut_x_entry.insert(0, "1580"); self.cut_x_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(b_detect_row, text="Y:").pack(side=tk.LEFT)
        self.cut_y_entry = ttk.Entry(b_detect_row, width=5); self.cut_y_entry.insert(0, "30"); self.cut_y_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(b_detect_row, text="W:").pack(side=tk.LEFT)
        self.cut_w_entry = ttk.Entry(b_detect_row, width=5); self.cut_w_entry.insert(0, "290"); self.cut_w_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(b_detect_row, text="H:").pack(side=tk.LEFT)
        self.cut_h_entry = ttk.Entry(b_detect_row, width=5); self.cut_h_entry.insert(0, "70"); self.cut_h_entry.pack(side=tk.LEFT, padx=(2, 10))

        blur_box = ttk.LabelFrame(self.tab_cutter, text=" 3б. Размытие областей (сколько угодно, можно без него) ", padding="6")
        blur_box.pack(fill=tk.X, pady=3)
        bl_top = ttk.Frame(blur_box); bl_top.pack(fill=tk.X, pady=2)
        self.use_blur_var = tk.BooleanVar(value=False)
        self.cut_blur_zones = []
        ttk.Checkbutton(bl_top, text="💧 Размывать области", variable=self.use_blur_var).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(bl_top, text="➕ Добавить область (мышкой)", command=self.add_cut_blur_zone).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bl_top, text="🗑 Удалить", command=self.remove_cut_blur_zone).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bl_top, text="🧹 Очистить все", command=self.clear_cut_blur_zones).pack(side=tk.LEFT)

        bl_list_row = ttk.Frame(blur_box); bl_list_row.pack(fill=tk.X, pady=(3, 0))
        self.cut_blur_listbox = tk.Listbox(bl_list_row, height=3, selectmode=tk.EXTENDED, font=("Consolas", 9))
        self.cut_blur_listbox.pack(side=tk.LEFT, fill=tk.X, expand=True)
        bl_scroll = ttk.Scrollbar(bl_list_row, orient=tk.VERTICAL, command=self.cut_blur_listbox.yview)
        bl_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.cut_blur_listbox.config(yscrollcommand=bl_scroll.set)

        dict_box = ttk.LabelFrame(self.tab_cutter, text=" 4. Словарь матов ru_curse_words.txt ", padding="6")
        dict_box.pack(fill=tk.X, pady=3)
        ttk.Label(dict_box, text="Словарь (.txt):").grid(row=0, column=0, sticky=tk.W)
        self.swears_file_entry = ttk.Entry(dict_box, width=58)
        self.swears_file_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(dict_box, text="Обзор...", command=self.browse_swears_file).grid(row=0, column=2)
        dict_box.columnconfigure(1, weight=1)

        bounds_box = ttk.LabelFrame(self.tab_cutter, text=" 5. Режим матча / Финал турнира (Таймкоды карт) ", padding="6")
        bounds_box.pack(fill=tk.X, pady=3)

        mode_row = ttk.Frame(bounds_box)
        mode_row.pack(fill=tk.X, pady=2)
        self.series_mode_var = tk.StringVar(value="series")
        ttk.Radiobutton(mode_row, text="🏆 Серия карт (Финал турнира из 2–4 карт)", value="series", variable=self.series_mode_var, command=self.toggle_mode_view).pack(side=tk.LEFT, padx=(0, 20))
        ttk.Radiobutton(mode_row, text="Одиночный матч (1 игра)", value="single", variable=self.series_mode_var, command=self.toggle_mode_view).pack(side=tk.LEFT)
        self.btn_detect_maps = ttk.Button(mode_row, text="🔎 Найти карты", command=self.auto_detect_maps)
        self.btn_detect_maps.pack(side=tk.RIGHT)

        self.single_frame = ttk.Frame(bounds_box)
        ttk.Label(self.single_frame, text="Начало драфта:").pack(side=tk.LEFT)
        self.start_time_entry = ttk.Entry(self.single_frame, width=9); self.start_time_entry.insert(0, "00:00:00"); self.start_time_entry.pack(side=tk.LEFT, padx=(5, 20))
        ttk.Label(self.single_frame, text="Падение трона:").pack(side=tk.LEFT)
        self.end_time_entry = ttk.Entry(self.single_frame, width=9); self.end_time_entry.pack(side=tk.LEFT, padx=(5, 10))

        self.series_frame = ttk.Frame(bounds_box)
        self.series_frame.pack(fill=tk.X, pady=4)

        r_m1 = ttk.Frame(self.series_frame); r_m1.pack(fill=tk.X, pady=2)
        ttk.Label(r_m1, text="Карта 1:", font=("Arial", 9, "bold")).pack(side=tk.LEFT)
        self.m1_s = ttk.Entry(r_m1, width=8); self.m1_s.insert(0, "00:25:00"); self.m1_s.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Label(r_m1, text="—").pack(side=tk.LEFT)
        self.m1_e = ttk.Entry(r_m1, width=8); self.m1_e.insert(0, "01:15:00"); self.m1_e.pack(side=tk.LEFT, padx=(2, 20))
        ttk.Label(r_m1, text="Карта 2:", font=("Arial", 9, "bold")).pack(side=tk.LEFT)
        self.m2_s = ttk.Entry(r_m1, width=8); self.m2_s.insert(0, "01:40:00"); self.m2_s.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Label(r_m1, text="—").pack(side=tk.LEFT)
        self.m2_e = ttk.Entry(r_m1, width=8); self.m2_e.insert(0, "02:35:00"); self.m2_e.pack(side=tk.LEFT, padx=2)

        r_m2 = ttk.Frame(self.series_frame); r_m2.pack(fill=tk.X, pady=2)
        ttk.Label(r_m2, text="Карта 3:", font=("Arial", 9, "bold")).pack(side=tk.LEFT)
        self.m3_s = ttk.Entry(r_m2, width=8); self.m3_s.insert(0, "03:00:00"); self.m3_s.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Label(r_m2, text="—").pack(side=tk.LEFT)
        self.m3_e = ttk.Entry(r_m2, width=8); self.m3_e.insert(0, "03:55:00"); self.m3_e.pack(side=tk.LEFT, padx=(2, 20))
        ttk.Label(r_m2, text="Карта 4:", font=("Arial", 9, "bold")).pack(side=tk.LEFT)
        self.m4_s = ttk.Entry(r_m2, width=8); self.m4_s.insert(0, "04:20:00"); self.m4_s.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Label(r_m2, text="—").pack(side=tk.LEFT)
        self.m4_e = ttk.Entry(r_m2, width=8); self.m4_e.insert(0, "05:15:00"); self.m4_e.pack(side=tk.LEFT, padx=2)
        ttk.Label(r_m2, text="Карта 5:", font=("Arial", 9, "bold")).pack(side=tk.LEFT)
        self.m5_s = ttk.Entry(r_m2, width=8); self.m5_s.insert(0, "05:40:00"); self.m5_s.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Label(r_m2, text="—").pack(side=tk.LEFT)
        self.m5_e = ttk.Entry(r_m2, width=8); self.m5_e.insert(0, "06:35:00"); self.m5_e.pack(side=tk.LEFT, padx=2)

        draft_row = ttk.Frame(self.series_frame); draft_row.pack(fill=tk.X, pady=2)
        ttk.Label(draft_row, text="Драфт (пики), мин:", font=("Arial", 8, "bold")).pack(side=tk.LEFT)
        self.draft_min_spins = []
        for _i in range(5):
            ttk.Label(draft_row, text=f"К{_i + 1}", font=("Arial", 8)).pack(side=tk.LEFT, padx=(6, 0))
            _sp = ttk.Spinbox(draft_row, from_=0.5, to=30.0, increment=0.5, width=4)
            _sp.set("1.5")
            _sp.pack(side=tk.LEFT)
            self.draft_min_spins.append(_sp)

        ttk.Label(self.series_frame, text="* В каждую карту гарантированно попадут ДРАФТ (сколько указано в «Драфт, мин») и ТРОН (120с)", font=("Arial", 8, "italic"), foreground="#00aa00").pack(anchor=tk.W, pady=2)

        story_box = ttk.LabelFrame(self.tab_cutter, text=" 6. Хронометраж и Синхронизация звука ", padding="6")
        story_box.pack(fill=tk.X, pady=3)
        t_sub = ttk.Frame(story_box); t_sub.pack(fill=tk.X)
        self.target_label = ttk.Label(t_sub, text="Длина ролика: 120 минут (2 часа)", font=("Arial", 10, "bold"))
        self.target_label.pack(side=tk.LEFT)

        btn_box = ttk.Frame(t_sub); btn_box.pack(side=tk.RIGHT)
        for m in [30, 60, 90, 120, 150]:
            lbl_b = f"{m} мин" if m < 60 else f"{m//60}ч" if m % 60 == 0 else f"{m}м"
            ttk.Button(btn_box, text=lbl_b, width=5, command=lambda v=m: self.set_cut_duration(v)).pack(side=tk.LEFT, padx=2)

        self.cut_slider = ttk.Scale(story_box, from_=20, to=180, orient=tk.HORIZONTAL, command=self.on_cut_slider)
        self.cut_slider.set(120)
        self.cut_slider.pack(fill=tk.X, pady=3)

        opts_box = ttk.Frame(story_box); opts_box.pack(fill=tk.X, pady=2)
        self.keep_teaser_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_box, text="⚡ YouTube-Хук (3 момента)", variable=self.keep_teaser_var).pack(side=tk.LEFT, padx=(0, 15))
        self.keep_intro_var = tk.BooleanVar(value=True); ttk.Checkbutton(opts_box, text="Все пики", variable=self.keep_intro_var).pack(side=tk.LEFT, padx=(0, 15))
        self.keep_outro_var = tk.BooleanVar(value=True); ttk.Checkbutton(opts_box, text="Все троны", variable=self.keep_outro_var).pack(side=tk.LEFT, padx=(0, 15))
        self.keep_kills_var = tk.BooleanVar(value=True); ttk.Checkbutton(opts_box, text="⚔️ Все килы (CV-счёт)", variable=self.keep_kills_var).pack(side=tk.LEFT, padx=(0, 15))
        self.smart_fill_var = tk.BooleanVar(value=False); ttk.Checkbutton(opts_box, text="🤖 Умный добор (DeepSeek)", variable=self.smart_fill_var).pack(side=tk.LEFT, padx=(0, 15))
        self.legacy_cutter_mode_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_box, text="📼 Старый режим (максимум килов, без жесткого лимита времени)", variable=self.legacy_cutter_mode_var).pack(side=tk.LEFT, padx=(0, 15))
        self.smooth_cuts_var = tk.BooleanVar(value=True); ttk.Checkbutton(opts_box, text="✨ Плавные склейки (Fade)", variable=self.smooth_cuts_var).pack(side=tk.LEFT, padx=(0, 15))
        self.censor_after_cut_var = tk.BooleanVar(value=True); ttk.Checkbutton(opts_box, text="🔇 Mute", variable=self.censor_after_cut_var).pack(side=tk.LEFT, padx=(0, 15))

        ttk.Label(opts_box, text="Сдвиг звука (мс):").pack(side=tk.LEFT)
        self.audio_delay_spin = ttk.Spinbox(opts_box, from_=-1000, to=1000, increment=50, width=5)
        self.audio_delay_spin.set(0)
        self.audio_delay_spin.pack(side=tk.LEFT, padx=(2, 0))

        tcam_row = ttk.Frame(story_box); tcam_row.pack(fill=tk.X, pady=2)
        self.teaser_cam_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(tcam_row, text="📷 Хук из вебки (крупный план вместо игры)",
                        variable=self.teaser_cam_var).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(tcam_row, text="🔍 Указать вебку", command=self.open_teaser_cam_selector).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(tcam_row, text="X:").pack(side=tk.LEFT); self.teaser_cam_x = ttk.Entry(tcam_row, width=5); self.teaser_cam_x.insert(0, "1520"); self.teaser_cam_x.pack(side=tk.LEFT, padx=2)
        ttk.Label(tcam_row, text="Y:").pack(side=tk.LEFT); self.teaser_cam_y = ttk.Entry(tcam_row, width=5); self.teaser_cam_y.insert(0, "720"); self.teaser_cam_y.pack(side=tk.LEFT, padx=2)
        ttk.Label(tcam_row, text="W:").pack(side=tk.LEFT); self.teaser_cam_w = ttk.Entry(tcam_row, width=5); self.teaser_cam_w.insert(0, "400"); self.teaser_cam_w.pack(side=tk.LEFT, padx=2)
        ttk.Label(tcam_row, text="H:").pack(side=tk.LEFT); self.teaser_cam_h = ttk.Entry(tcam_row, width=5); self.teaser_cam_h.insert(0, "300"); self.teaser_cam_h.pack(side=tk.LEFT, padx=2)

        tg_box = ttk.LabelFrame(self.tab_cutter, text=" 7. Своё интро (после начальной нарезки) ", padding="6")
        tg_box.pack(fill=tk.X, pady=3)

        tg_top = ttk.Frame(tg_box); tg_top.pack(fill=tk.X, pady=2)
        self.custom_intro_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(tg_top, text="Вставлять своё интро после хука", variable=self.custom_intro_var).pack(side=tk.LEFT, padx=(0, 15))
        ttk.Button(tg_top, text="👁 Превью", command=self.preview_custom_intro).pack(side=tk.LEFT)

        tg_row = ttk.Frame(tg_box); tg_row.pack(fill=tk.X, pady=2)
        ttk.Label(tg_row, text="Видео:").pack(side=tk.LEFT)
        self.custom_intro_entry = ttk.Entry(tg_row, width=48); self.custom_intro_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Button(tg_row, text="Обзор...", command=self.browse_custom_intro).pack(side=tk.LEFT)
        ttk.Label(tg_box, text="Ролик подгоняется под размер и fps готового видео, звук сохраняется.",
                  font=("Arial", 8, "italic"), foreground="#00aa00").pack(anchor=tk.W, pady=(2, 0))

        adv_box = ttk.LabelFrame(self.tab_cutter, text=" 8. Реклама в готовый ролик (в ближайшей паузе речи) ", padding="6")
        adv_box.pack(fill=tk.X, pady=3)

        adv_top = ttk.Frame(adv_box); adv_top.pack(fill=tk.X, pady=2)
        self.ad_cut_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(adv_top, text="Вставлять рекламный ролик", variable=self.ad_cut_var).pack(side=tk.LEFT, padx=(0, 15))
        ttk.Label(adv_top, text="На:").pack(side=tk.LEFT)
        self.ad_cut_time_entry = ttk.Entry(adv_top, width=22); self.ad_cut_time_entry.insert(0, "01:00"); self.ad_cut_time_entry.pack(side=tk.LEFT, padx=5)
        ttk.Label(adv_top, text="(один или несколько через запятую; ищет паузу ±30с)", font=("Arial", 8, "italic"), foreground="#00aa00").pack(side=tk.LEFT)

        adv_row = ttk.Frame(adv_box); adv_row.pack(fill=tk.X, pady=2)
        ttk.Label(adv_row, text="Ролик (MP4):").pack(side=tk.LEFT)
        self.ad_cut_entry = ttk.Entry(adv_row, width=48); self.ad_cut_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Button(adv_row, text="Обзор...", command=self.browse_ad_cut_file).pack(side=tk.LEFT)

        tg_full_box = ttk.LabelFrame(self.tab_cutter, text=" 9. Полные катки для Telegram (без цензуры) ", padding="6")
        tg_full_box.pack(fill=tk.X, pady=3)
        tg_full_row = ttk.Frame(tg_full_box); tg_full_row.pack(fill=tk.X, pady=2)
        self.tg_full_maps_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(tg_full_row, text="📲 Сохранять полные катки для ТГ (без цензуры)",
                        variable=self.tg_full_maps_var).pack(side=tk.LEFT, padx=(0, 15))
        ttk.Label(tg_full_row, text="Лимит части:").pack(side=tk.LEFT)
        self.tg_full_limit_var = tk.StringVar(value="2 ГБ")
        ttk.Combobox(tg_full_row, textvariable=self.tg_full_limit_var, state="readonly", width=16,
                     values=["2 ГБ", "4 ГБ (Premium)", "Не резать"]).pack(side=tk.LEFT, padx=5)
        ttk.Label(tg_full_box,
                  text="Вырезает карты целиком без потери качества (-c copy за ~10с). Если тяжелее лимита — режет на части.",
                  font=("Arial", 8, "italic"), foreground="#00aa00").pack(anchor=tk.W, pady=(2, 0))

        run_row = ttk.Frame(self.tab_cutter)
        run_row.pack(fill=tk.X, pady=6)
        self.btn_run_cutter = ttk.Button(run_row, text="▶ СОБРАТЬ ФИНАЛ (БЕЗ РАССИНХРОНА)", command=self.start_cutter)
        self.btn_run_cutter.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5)
        self.btn_plan_cutter = ttk.Button(run_row, text="📋 Проверить план", command=self.start_cutter_plan)
        self.btn_plan_cutter.pack(side=tk.LEFT, padx=(6, 0), ipady=5)

    def browse_cut_input(self):
        fn = filedialog.askopenfilename(title="Выберите VOD", filetypes=[("Видео", "*.mp4 *.mkv *.avi *.ts *.flv"), ("Все", "*.*")])
        if fn:
            self.cut_input_entry.delete(0, tk.END); self.cut_input_entry.insert(0, os.path.normpath(fn))
            d, b = os.path.split(fn); name, _ = os.path.splitext(b)
            self.cut_output_entry.delete(0, tk.END); self.cut_output_entry.insert(0, os.path.normpath(os.path.join(d, f"{name}_FINAL_SERIES.mp4")))
            self.save_settings()

    def _refresh_cut_blur_listbox(self):
        if not hasattr(self, "cut_blur_listbox"):
            return
        self.cut_blur_listbox.delete(0, tk.END)
        for idx, (bx, by, bw, bh) in enumerate(self.cut_blur_zones, 1):
            self.cut_blur_listbox.insert(tk.END, f"#{idx}  X={bx}, Y={by}, W={bw}, H={bh}")

    def add_cut_blur_zone(self):
        video_p = self.cut_input_entry.get().strip()
        if not video_p or not os.path.exists(video_p):
            messagebox.showerror("Ошибка", "Сначала выберите исходный VOD!")
            return
        overlays = [
            (bx, by, bw, bh, "#ff5020", f"BLUR #{idx}")
            for idx, (bx, by, bw, bh) in enumerate(self.cut_blur_zones, 1)
        ]
        def _on_pick(ux, uy, uw, uh, _fw, _fh):
            if uw > 10 and uh > 10:
                self.cut_blur_zones.append([ux, uy, uw, uh])
                self.use_blur_var.set(True)
                self._refresh_cut_blur_listbox()
                self.save_settings()
        self.open_tk_roi_selector(
            video_p, f"Область размытия #{len(self.cut_blur_zones) + 1}",
            on_select=_on_pick, overlays=overlays,
        )

    def remove_cut_blur_zone(self):
        sel = list(self.cut_blur_listbox.curselection())
        if not sel:
            return
        for idx in reversed(sel):
            if 0 <= idx < len(self.cut_blur_zones):
                self.cut_blur_zones.pop(idx)
        if not self.cut_blur_zones:
            self.use_blur_var.set(False)
        self._refresh_cut_blur_listbox()
        self.save_settings()

    def clear_cut_blur_zones(self):
        self.cut_blur_zones.clear()
        self.use_blur_var.set(False)
        self._refresh_cut_blur_listbox()
        self.save_settings()

    def open_teaser_cam_selector(self):
        video_p = self.cut_input_entry.get().strip()
        if not video_p or not os.path.exists(video_p):
            messagebox.showerror("Ошибка", "Сначала выберите исходный VOD!"); return
        overlays = []
        try:
            overlays.append((int(self.teaser_cam_x.get()), int(self.teaser_cam_y.get()),
                             int(self.teaser_cam_w.get()), int(self.teaser_cam_h.get()), "#00dd66", "ХУК-ВЕБКА"))
        except Exception:
            pass
        def _on_pick(ux, uy, uw, uh, _fw, _fh):
            if uw > 40 and uh > 40:
                for entry, val in ((self.teaser_cam_x, ux), (self.teaser_cam_y, uy),
                                   (self.teaser_cam_w, uw), (self.teaser_cam_h, uh)):
                    entry.delete(0, tk.END)
                    entry.insert(0, str(val))
                self.teaser_cam_var.set(True)
                self.save_settings()
        self.open_tk_roi_selector(video_p, "Выделите ВЕБКУ для хука", on_select=_on_pick, overlays=overlays)

    def browse_cut_chat_vid(self):
        fn = filedialog.askopenfilename(title="Выберите видео чата", filetypes=[("Видео", "*.mp4 *.mov *.mkv *.webm"), ("Все", "*.*")])
        if fn:
            self.cut_chat_vid_entry.delete(0, tk.END); self.cut_chat_vid_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_cut_chat_json(self):
        fn = filedialog.askopenfilename(title="Выберите JSON чата (для хайп-анализа)", filetypes=[("JSON чата", "*.json"), ("Все", "*.*")])
        if fn:
            self.cut_chat_json_entry.delete(0, tk.END); self.cut_chat_json_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_cut_output(self):
        fn = filedialog.asksaveasfilename(title="Сохранить как", defaultextension=".mp4", filetypes=[("MP4", "*.mp4")])
        if fn:
            self.cut_output_entry.delete(0, tk.END); self.cut_output_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_custom_intro(self):
        fn = filedialog.askopenfilename(title="Выберите своё интро",
                                        filetypes=[("Видео", "*.mp4 *.mov *.mkv *.webm"), ("Все", "*.*")])
        if fn:
            self.custom_intro_entry.delete(0, tk.END)
            self.custom_intro_entry.insert(0, os.path.normpath(fn))
            self.custom_intro_var.set(True)
            self.save_settings()

    def prepare_intro_clip(self, out_path, target_rms=None, src_override=None, ref_video=None, crf=22):
        """Подгоняет своё интро под параметры готового видео, чтобы склейка не развалилась."""
        src = (src_override if src_override is not None else self.custom_intro_entry.get()).strip()
        if not src or not os.path.exists(src):
            raise RuntimeError("Выберите файл интро")

        W, H, fps, has_audio, dur = probe_media(self.ffmpeg_bin, src)
        if not dur:
            raise RuntimeError("Не удалось прочитать интро")
        # Квантуем длительность к 1/60 с, чтобы видео и аудио интро совпали до кадра
        dur = max(0.5, round(float(dur) * 60.0) / 60.0)
        # целевые параметры берём с исходного VOD из вкладки.
        # fps жёстко 60, yuv420p, pcm_s16le 44100 stereo: иначе склейка -c copy развалится
        vid = (ref_video if ref_video is not None else self.cut_input_entry.get()).strip()
        vw, vh, _, _, _ = probe_media(self.ffmpeg_bin, vid) if vid and os.path.exists(vid) else (None, None, None, None, None)
        vw = vw or 1920
        vh = vh or 1080
        out_fps = 60

        vf = (f"scale={vw}:{vh}:force_original_aspect_ratio=decrease,"
              f"pad={vw}:{vh}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,"
              f"fps={out_fps},format=yuv420p,{_COLOR_VF},trim=0:{dur:.4f},setpts=PTS-STARTPTS")
        af_parts = ["asetpts=PTS-STARTPTS", "aresample=44100:first_pts=0",
                    "aformat=sample_fmts=s16:channel_layouts=stereo"]
        if has_audio and target_rms:
            intro_rms = measure_audio_rms(src, self.ffmpeg_bin, max_sec=30)
            gain = match_volume_gain(target_rms, intro_rms)
            if abs(gain - 1.0) > 0.08:
                af_parts.append(f"volume={gain:.3f}")
                self.log(f"[ИНТРО] Выровнял громкость интро под стрим (x{gain:.2f}).")
        # подрезаем и добиваем тишиной ровно до длины видео интро — иначе звук всего ролика съедет
        af_parts.append(f"atrim=0:{dur:.4f}")
        af_parts.append(f"apad=whole_dur={dur:.4f}")

        cmd = [self.ffmpeg_bin, "-y", "-i", src]
        if not has_audio:
            cmd += ["-f", "lavfi", "-t", f"{dur:.4f}", "-i", "anullsrc=r=44100:cl=stereo",
                    "-map", "0:v", "-map", "1:a"]
        else:
            cmd += ["-map", "0:v", "-map", "0:a"]
        cmd += ["-vf", vf, "-af", ",".join(af_parts), "-t", f"{dur:.4f}"]
        cmd += video_enc_args(self.ffmpeg_bin, "ultrafast", crf, out_fps) + _COLOR_ARGS
        # звук строго как у остальных кусков: PCM 44100 stereo, иначе потоковая склейка даст шум
        cmd += ["-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2", out_path]
        r = ffmpeg_run(cmd, self.ffmpeg_bin, self.log)
        if r.returncode != 0:
            raise RuntimeError("Интро не подготовилось:\n" + r.stderr.strip()[-300:])
        return probe_media(self.ffmpeg_bin, out_path)[4] or dur

    def preview_custom_intro(self):
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intro_preview.mp4")
        try:
            self.prepare_intro_clip(out)
            self.log(f"[ИНТРО] Превью собрано: {out}")
            os.startfile(out)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def auto_detect_maps(self):
        inp = self.cut_input_entry.get().strip()
        if not inp or not os.path.exists(inp):
            messagebox.showerror("Ошибка", "Сначала выберите исходный VOD!")
            return
        self.set_busy(True)

        def worker():
            try:
                self.log(f"[АВТОКАРТЫ] Сканирую VOD (1 кадр / 15 с): {os.path.basename(inp)}...")
                found = detect_dota_maps(inp, self.ffmpeg_bin, self.log)
                if not found:
                    self.log("[АВТОКАРТЫ] Игровой HUD Dota 2 не найден — проверьте разрешение или задайте карты вручную.")
                    return

                def apply_maps():
                    if len(found) == 1:
                        self.series_mode_var.set("single")
                        self.toggle_mode_view()
                        self.start_time_entry.delete(0, tk.END); self.start_time_entry.insert(0, format_time_hms(found[0][0]))
                        self.end_time_entry.delete(0, tk.END); self.end_time_entry.insert(0, format_time_hms(found[0][1]))
                    else:
                        self.series_mode_var.set("series")
                        self.toggle_mode_view()
                        pairs = [(self.m1_s, self.m1_e), (self.m2_s, self.m2_e), (self.m3_s, self.m3_e),
                                 (self.m4_s, self.m4_e), (self.m5_s, self.m5_e)]
                        for idx, (es, ee) in enumerate(pairs):
                            es.delete(0, tk.END); ee.delete(0, tk.END)
                            if idx < len(found):
                                es.insert(0, format_time_hms(found[idx][0]))
                                ee.insert(0, format_time_hms(found[idx][1]))
                    self.save_settings()
                    summary = "\n".join(
                        f"Карта {i + 1}: {format_time_hms(s)} — {format_time_hms(e)} ({int((e - s) // 60)} мин)"
                        for i, (s, e) in enumerate(found)
                    )
                    self.log("[АВТОКАРТЫ] Заполнены границы:\n" + summary)
                    messagebox.showinfo("Карты найдены", f"Найдено карт: {len(found)}\n\n{summary}")

                self.root.after(0, apply_maps)
            except CancelledError:
                self.log("[АВТОКАРТЫ] Поиск остановлен пользователем.")
            except Exception as e:
                self.log(f"[АВТОКАРТЫ] Ошибка: {e}")
            finally:
                self.root.after(0, self.set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _snapshot_montage_params(self):
        """Снимает все настройки вкладки «Монтаж» в главном потоке Tk (исключает гонки из воркера)."""
        def _int_box(entries, fallback):
            try:
                return tuple(int(e.get()) for e in entries)
            except Exception:
                return fallback

        draft_vals = []
        for sp in getattr(self, "draft_min_spins", []):
            try:
                draft_vals.append(float(sp.get()))
            except Exception:
                draft_vals.append(1.5)

        try:
            delay_ms = int(self.audio_delay_spin.get())
        except Exception:
            delay_ms = 0

        smart_key = ((self.deepseek_key_entry.get().strip() if hasattr(self, "deepseek_key_entry") else "")
                     or os.environ.get("DEEPSEEK_API_KEY", "").strip())
        ad_req = tuple(parse_time_list(self.ad_cut_time_entry.get()) or []) if hasattr(self, "ad_cut_time_entry") else ()
        blur_on = getattr(self, "use_blur_var", None) is not None and self.use_blur_var.get()
        blur_zones = tuple(tuple(int(v) for v in z) for z in getattr(self, "cut_blur_zones", [])) if blur_on else ()

        return MontageSnapshot(
            target_mins=int(self.cut_slider.get()),
            legacy_mode=bool(self.legacy_cutter_mode_var.get()),
            use_chat=bool(self.use_chat_var.get()),
            do_teaser=bool(self.keep_teaser_var.get()),
            do_censor=bool(self.censor_after_cut_var.get()),
            use_overlay=bool(self.use_overlay_var.get()),
            do_keep_kills=bool(self.keep_kills_var.get()),
            do_smooth=bool(self.smooth_cuts_var.get()),
            keep_intro=bool(self.keep_intro_var.get()),
            keep_outro=bool(self.keep_outro_var.get()),
            smart_fill=bool(getattr(self, "smart_fill_var", None) is not None and self.smart_fill_var.get()),
            smart_key=smart_key,
            chat_json_path=(self.cut_chat_json_entry.get().strip() if hasattr(self, "cut_chat_json_entry") else ""),
            maps=tuple(self.get_parsed_maps()),
            draft_mins=tuple(draft_vals),
            blur_zones=blur_zones,
            do_tg_full=bool(getattr(self, "tg_full_maps_var", None) is not None and self.tg_full_maps_var.get()),
            tg_full_limit=(self.tg_full_limit_var.get() if hasattr(self, "tg_full_limit_var") else "2 ГБ"),
            teaser_cam_on=bool(getattr(self, "teaser_cam_var", None) is not None and self.teaser_cam_var.get()),
            teaser_cam_box=_int_box((self.teaser_cam_x, self.teaser_cam_y, self.teaser_cam_w, self.teaser_cam_h), (1520, 720, 400, 300)),
            custom_intro_on=bool(getattr(self, "custom_intro_var", None) is not None and self.custom_intro_var.get()),
            custom_intro_file=(self.custom_intro_entry.get().strip() if hasattr(self, "custom_intro_entry") else ""),
            ad_cut_on=bool(getattr(self, "ad_cut_var", None) is not None and self.ad_cut_var.get()),
            ad_cut_file=(self.ad_cut_entry.get().strip() if hasattr(self, "ad_cut_entry") else ""),
            ad_cut_times=ad_req,
            chat_box=_int_box((self.cut_chat_x_entry, self.cut_chat_y_entry, self.cut_chat_w_entry, self.cut_chat_h_entry), (35, 240, 340, 550)),
            banner_box=_int_box((self.cut_x_entry, self.cut_y_entry, self.cut_w_entry, self.cut_h_entry), (1580, 30, 290, 70)),
            audio_delay_ms=delay_ms,
        )

    def start_cutter_plan(self):
        self.save_settings()
        inp = self.cut_input_entry.get().strip()
        if not inp or not os.path.exists(inp):
            messagebox.showerror("Ошибка", "Исходный VOD не найден!"); return
        snap = self._snapshot_montage_params()
        self.set_busy(True)
        threading.Thread(target=self.run_cutter_pipeline, args=(inp, "", "", "", "", True, snap), daemon=True).start()

    def start_cutter(self):
        self.save_settings()
        inp = self.cut_input_entry.get().strip()
        chat_vid = self.cut_chat_vid_entry.get().strip()
        out = self.cut_output_entry.get().strip()
        sw_file = self.swears_file_entry.get().strip()
        png_file = self.overlay_file_entry.get().strip()

        if not inp or not os.path.exists(inp): messagebox.showerror("Ошибка", "Исходный VOD не найден!"); return
        if not out: messagebox.showerror("Ошибка", "Укажите путь сохранения!"); return

        if self.use_overlay_var.get() and (not png_file or not os.path.exists(png_file)):
            messagebox.showerror("Ошибка", "PNG файл не найден!"); return

        if self.censor_after_cut_var.get() and (not sw_file or not os.path.exists(sw_file)):
            messagebox.showerror("Ошибка", "ru_curse_words.txt не найден!"); return

        if getattr(self, "custom_intro_var", None) is not None and self.custom_intro_var.get():
            ci = self.custom_intro_entry.get().strip()
            if not ci or not os.path.exists(ci):
                messagebox.showerror("Ошибка", "Выберите файл интро!"); return

        if getattr(self, "ad_cut_var", None) is not None and self.ad_cut_var.get():
            adf = self.ad_cut_entry.get().strip()
            if not adf or not os.path.exists(adf):
                messagebox.showerror("Ошибка", "Выберите рекламный ролик для вставки!"); return
            if not parse_time_list(self.ad_cut_time_entry.get()):
                messagebox.showerror("Ошибка", "Тайминг рекламы в формате 01:00 или 01:00, 25:00"); return

        out_dir = os.path.dirname(os.path.abspath(out))
        if out_dir: os.makedirs(out_dir, exist_ok=True)

        snap = self._snapshot_montage_params()
        self.set_busy(True)
        threading.Thread(target=self.run_cutter_pipeline, args=(inp, chat_vid, out, sw_file, png_file, False, snap), daemon=True).start()

    def run_cutter_pipeline(self, video_path, chat_video_path, output_path, swears_file, png_overlay, dry_run=False, snapshot=None):
        snap = snapshot if snapshot is not None else self._snapshot_montage_params()
        job_dir = tempfile.mkdtemp(prefix="d2s_montage_", dir=TEMP_DIR)
        temp_audio = os.path.join(job_dir, "analysis_audio.wav")
        temp_clips_dir = os.path.join(job_dir, "clips_vod")
        temp_list = os.path.join(temp_clips_dir, "list.txt")
        temp_concat_video = os.path.join(job_dir, "concat_raw.mkv")

        temp_chat_clips_dir = os.path.join(job_dir, "clips_chat")
        temp_chat_list = os.path.join(temp_chat_clips_dir, "list_chat.txt")
        do_chat = snap.use_chat and bool(chat_video_path) and os.path.exists(chat_video_path)
        chat_has_alpha = video_has_alpha(self.ffmpeg_bin, chat_video_path) if do_chat else False
        chat_ext = ".mov" if chat_has_alpha else ".mkv"
        temp_concat_chat = os.path.join(job_dir, f"concat_chat{chat_ext}")
        do_teaser = snap.do_teaser
        do_censor = snap.do_censor
        do_overlay = snap.use_overlay and bool(png_overlay) and os.path.exists(png_overlay)
        do_keep_kills = snap.do_keep_kills
        do_smooth = snap.do_smooth
        blur_zones = list(snap.blur_zones)
        do_tg_full = snap.do_tg_full
        tg_full_limit = snap.tg_full_limit

        clean_audio_wav = None

        try:
            if not dry_run:
                _check_temp_disk_space(TEMP_DIR, min_gb=12.0, log=self.log)
            target_mins = snap.target_mins
            total_target_sec = target_mins * 60.0
            self.log("=" * 60)
            self.log(f"СТАРТ МОНТАЖА СЕРИИ: {os.path.basename(video_path)}")
            if do_chat: self.log(f"Подключено видео чата Twitch: {os.path.basename(chat_video_path)}")
            self.log(f"Целевой хронометраж: {target_mins} минут ({target_mins//60}ч {target_mins%60}м).")

            # умный добор: расшифровка всего VOD -> DeepSeek ищет яркие моменты, которых нет в монтаже
            smart_rows = None
            smart_key = snap.smart_key
            if snap.smart_fill:
                if not smart_key:
                    self.log("[ДОБОР] Нет ключа DeepSeek — умный добор пропущен.")
                elif not WHISPER_AVAILABLE:
                    self.log("[ДОБОР] faster-whisper не установлен — умный добор пропущен.")
                else:
                    self.log("[ДОБОР] Расшифровываю VOD для поиска пропущенных моментов (долго)...")
                    try:
                        smart_rows = transcribe_segments(video_path, self.log)
                    except CancelledError:
                        raise
                    except Exception as e:
                        self.log(f"[ДОБОР] Расшифровка не удалась: {e}")

            # Автопоиск JSON чата для хайп-анализа: поле в Монтаже -> соседний "*Chat.json" рядом с VOD
            chat_json_path = snap.chat_json_path
            if not chat_json_path or not os.path.exists(chat_json_path):
                chat_json_path = ""
                vod_dir, vod_bn = os.path.split(os.path.abspath(video_path))
                vod_stem = os.path.splitext(vod_bn)[0]
                cand_json = os.path.join(vod_dir, f"{vod_stem} - Chat.json")
                if os.path.exists(cand_json):
                    chat_json_path = cand_json
            if chat_json_path:
                self.log(f"[ЧАТ-ХАЙП] Подключён JSON чата: {os.path.basename(chat_json_path)}")

            # Извлечение аудио 16 кГц моно с кэшем в памяти (План -> Финал без повторного прогона)
            st_v = os.stat(video_path)
            vod_cache_key = (os.path.abspath(video_path), st_v.st_size, int(st_v.st_mtime))
            if not hasattr(self, "_vod_audio_cache"):
                self._vod_audio_cache = {}
            if vod_cache_key in self._vod_audio_cache:
                audio_16k_f32, rms_values, total_video_dur = self._vod_audio_cache[vod_cache_key]
                self.log("[АУДИО] Использую кэш аудио/RMS этого VOD (без повторного извлечения).")
                self.set_progress(10.0, "Аудио загружено из кэша")
            else:
                self.set_progress(4.0, "Извлечение аудио и анализ громкости...")
                cmd_audio = [self.ffmpeg_bin, "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", temp_audio]
                _run_tracked(cmd_audio)
                rate, raw_pcm = wavfile.read(temp_audio)
                data = raw_pcm.astype(np.float32)
                window_size = 16000
                num_windows = len(data) // window_size
                total_video_dur = float(num_windows)
                if num_windows > 0:
                    rms_values = np.sqrt(np.mean(data[:num_windows * window_size].reshape(num_windows, window_size) ** 2, axis=1))
                else:
                    rms_values = np.zeros(0, dtype=np.float32)
                audio_16k_f32 = data / 32768.0
                # Храним в кэше только последний VOD, чтобы не копить ОЗУ
                self._vod_audio_cache = {vod_cache_key: (audio_16k_f32, rms_values, total_video_dur)}
                self.set_progress(10.0, "Анализ аудио завершён")

            map_list = list(snap.maps)
            if not map_list: map_list = [(1, 0.0, total_video_dur)]

            self.log(f"Определено карт в серии: {len(map_list)} шт.")

            total_raw_maps_duration = 0.0
            parsed_maps_info = []
            for map_num, m_start, m_end in map_list:
                m_end_c = min(total_video_dur, m_end if m_end is not None else total_video_dur)
                raw_dur = max(10.0, m_end_c - m_start)
                total_raw_maps_duration += raw_dur
                parsed_maps_info.append((map_num, m_start, m_end_c, raw_dur))

            compression_ratio = min(1.0, total_target_sec / max(1.0, total_raw_maps_duration))
            self.log(f"[БАЛАНС] Исходная длина карт: {int(total_raw_maps_duration//60)} мин. Сжатие до: {int(total_target_sec//60)} мин (коэффициент {compression_ratio:.2f})")

            # 1. Тизер 12 сек
            teaser_segments = []
            if do_teaser and len(map_list) >= 1:
                self.log("Поиск 3 супер-моментов со всей серии для тизера...")
                all_series_peaks = []
                for _, ms, me in map_list:
                    me_c = me or total_video_dur
                    pks, _ = find_peaks(rms_values[int(ms):int(me_c)], distance=20)
                    for p in pks: all_series_peaks.append((int(ms) + p, rms_values[int(ms) + p]))

                all_series_peaks.sort(key=lambda x: x[1], reverse=True)
                chosen_pks = []
                for pt, score in all_series_peaks:
                    if all(abs(pt - cp) > 80.0 for cp in chosen_pks): chosen_pks.append(pt)
                    if len(chosen_pks) >= 3: break

                for cp in chosen_pks:
                    s_t = max(0.0, cp - 1.5)
                    teaser_segments.append([s_t, s_t + 4.0])

            # 2. Карты финала
# 2. Карты финала
            is_legacy_mode = snap.legacy_mode
            if is_legacy_mode:
                self.log("[РЕЖИМ] Включен СТАРЫЙ РЕЖИМ: сохраняем максимум килов без жесткого лимита времени.")
            else:
                self.log("[РЕЖИМ] Включен НОВЫЙ РЕЖИМ: строгий отбор под хронометраж.")

            all_story_segments = []
            story_priorities = []
            rms_norm_ref = float(np.percentile(rms_values, 99)) if len(rms_values) else 1.0
            rms_norm_ref = max(rms_norm_ref, 1.0)

            n_maps = max(1, len(parsed_maps_info))
            for m_idx, (map_num, m_start, m_end_c, m_dur) in enumerate(parsed_maps_info):
                self.set_progress(12.0 + 18.0 * (m_idx / n_maps), f"Анализ карты {map_num}/{n_maps} (килы, бой, чат)...")
                this_map_budget = m_dur * compression_ratio
                self.log(f"--- ОБРАБОТКА КАРТЫ {map_num} (длина {int(m_dur//60)} мин) ---")

                map_segs = []
                used_map_budget = 0.0

                # 1. Драфт (пики) и Трон — высший приоритет (10000), никогда не выкидываются
                draft_min = snap.draft_mins[map_num - 1] if (map_num - 1) < len(snap.draft_mins) else 1.5
                intro_len = max(0.0, draft_min * 60.0) if snap.keep_intro else 0.0
                intro_len = min(intro_len, max(0.0, m_dur - 60.0))
                if intro_len > 0 and m_dur > 180:
                    map_segs.append({'range': [m_start, m_start + intro_len], 'priority': 10000.0})
                    used_map_budget += intro_len
                    self.log(f"[ДРАФТ] Карта {map_num}: сохранено {intro_len / 60.0:.1f} мин с начала карты.")

                outro_len = 120.0 if snap.keep_outro else 0.0
                if outro_len > 0 and m_dur > (intro_len + outro_len + 60):
                    map_segs.append({'range': [m_end_c - outro_len, m_end_c], 'priority': 10000.0})
                    used_map_budget += outro_len

                # 2a. Хайп-анализ JSON чата по всей карте (если JSON есть)
                chat_hype_curve, chat_hype_moments = analyze_chat_hype(chat_json_path, m_start, m_end_c, self.log)

                # 2b. Детектор файтов v2 по ВСЕЙ карте (без мёртвых зон у драфта/трона!)
                # Приоритет зависит от реального числа килов (kill_count) + активности боя + хайпа чата
                cv_kill_segments = []
                if do_keep_kills:
                    cv_kill_segments = detect_dota_kills(
                        video_path, m_start, m_end_c, self.log,
                        rms_values=rms_values, chat_hype=chat_hype_curve, return_details=True,
                    )
                    for kf in cv_kill_segments:
                        k_s, k_e = kf["range"][0], kf["range"][1]
                        # В новом режиме не режем затяжные тимфайты (байбеки/Рошан) — даём до 210с
                        if not is_legacy_mode:
                            k_e = min(k_e, k_s + 210.0)
                        sub_k = rms_values[int(k_s):int(k_e)]
                        loud_bonus = 400.0 * min(1.0, (float(np.max(sub_k)) / rms_norm_ref) if len(sub_k) > 0 else 0.0)
                        kills_bonus = min(3000.0, kf["kills"] * 450.0)
                        dur_bonus = min(600.0, (k_e - k_s) * 3.0)
                        hype_bonus = 600.0 * kf.get("chat_hype", 0.0)
                        prio = 5000.0 + kills_bonus + dur_bonus + loud_bonus + hype_bonus
                        map_segs.append({'range': [k_s, k_e], 'priority': prio})
                        used_map_budget += (k_e - k_s)

                # 2c. Самостоятельные хайп-моменты из чата (сэйвы, Аегис, рофлы без килов — приоритет 3500..4400)
                if chat_hype_moments:
                    covered_k = [x['range'] for x in map_segs]
                    added_hype = 0
                    for hm in chat_hype_moments:
                        hs, he = hm["range"]
                        if any(hs < b and a < he for a, b in covered_k):
                            continue
                        map_segs.append({'range': [hs, he], 'priority': hm["priority"]})
                        covered_k.append([hs, he])
                        used_map_budget += (he - hs)
                        added_hype += 1
                    if added_hype:
                        self.log(f"[ЧАТ-ХАЙП] Карта {map_num}: добавлено моментов без килов: {added_hype}.")

                # 3. Аудио-пики (филлер, приоритет 0..500) — только добирают свободный бюджет,
                # но никогда не вытесняют реальные тимфайты
                rem_map_budget = this_map_budget - used_map_budget
                need_filler = (not is_legacy_mode and rem_map_budget > 30.0) or (is_legacy_mode and not cv_kill_segments)
                if need_filler:
                    mid_start = m_start + intro_len
                    mid_end = m_end_c - outro_len
                    mid_dur = max(10.0, mid_end - mid_start)
                    e_end = mid_start + (mid_dur * 0.35)
                    mf_end = mid_start + (mid_dur * 0.80)

                    tgt_calc = (rem_map_budget if rem_map_budget > 0 else this_map_budget * 0.4)

                    def get_peaks(s_sec, e_sec, tgt_sec, min_dist=25, is_early=False):
                        sub = rms_values[int(s_sec):int(e_sec)]
                        if len(sub) < 30 or tgt_sec <= 0: return []
                        pks, _ = find_peaks(sub, distance=min_dist)
                        cands = []
                        for p in pks:
                            peak_abs = int(s_sec) + p
                            pre_roll = 35.0 if not is_early else 25.0
                            post_roll = 15.0
                            act_start = max(s_sec, peak_abs - pre_roll)
                            act_end = min(e_sec, peak_abs + post_roll)
                            norm_prio = 500.0 * min(1.0, float(sub[p]) / rms_norm_ref)
                            cands.append({'range': [act_start, act_end], 'priority': norm_prio})
                        cands.sort(key=lambda x: x['priority'], reverse=True)
                        sel = []
                        acc_dur = 0.0
                        for c in cands:
                            sel.append(c)
                            acc_dur += (c['range'][1] - c['range'][0])
                            if acc_dur >= tgt_sec: break
                        return sel

                    map_segs.extend(get_peaks(mid_start, e_end, tgt_calc * 0.35, min_dist=20, is_early=True))
                    map_segs.extend(get_peaks(e_end, mf_end, tgt_calc * 0.45, min_dist=25))
                    map_segs.extend(get_peaks(mf_end, mid_end, tgt_calc * 0.20, min_dist=25))

                # 4. Умный добор: яркие моменты из расшифровки (приоритет 2000 — выше филлера, ниже тимфайтов)
                if smart_rows:
                    lo = m_start + intro_len
                    hi = m_end_c - outro_len
                    covered = [x['range'] for x in map_segs]
                    fresh = [(t, x) for t, x in smart_rows
                             if lo <= t <= hi and not any(a <= t <= b for a, b in covered)]
                    if fresh:
                        picks = deepseek_find_moments(fresh, smart_key, log=self.log)
                        added = 0
                        for pt, why in picks:
                            seg = [max(m_start, pt - 8.0), min(m_end_c, pt + 12.0)]
                            if any(seg[0] < b and a < seg[1] for a, b in covered):
                                continue
                            map_segs.append({'range': seg, 'priority': 2000.0})
                            covered.append(seg)
                            added += 1
                            self.log(f"[ДОБОР] +{format_time_hms(seg[0])} — {why}")
                        if added:
                            self.log(f"[ДОБОР] Карта {map_num}: добавлено моментов {added}.")

                # Склейка перекрывающихся и близких сцен (промежуток < 7 с не вырезаем — иначе рваная речь)
                raw_intervals = sorted(map_segs, key=lambda x: x['range'][0])
                merged_intervals = []
                for item in raw_intervals:
                    r = item['range']
                    p = item['priority']
                    if not merged_intervals:
                        merged_intervals.append({'range': r[:], 'priority': p})
                    elif r[0] <= merged_intervals[-1]['range'][1] + 7.0:
                        merged_intervals[-1]['range'][1] = max(merged_intervals[-1]['range'][1], r[1])
                        merged_intervals[-1]['priority'] = max(merged_intervals[-1]['priority'], p)
                    else:
                        merged_intervals.append({'range': r[:], 'priority': p})

                # В СТАРОМ РЕЖИМЕ берем все килы и сцены карты без вырезания
                if is_legacy_mode:
                    selected_items = merged_intervals
                else:
                    # В НОВОМ РЕЖИМЕ укладываемся в бюджет карты:
                    # сначала гарантированно берём драфт/трон (10000) и тимфайты (5000+), затем добор и филлер
                    merged_intervals.sort(key=lambda x: x['priority'], reverse=True)
                    selected_items = []
                    cur_map_total = 0.0
                    for item in merged_intervals:
                        dur = item['range'][1] - item['range'][0]
                        if item['priority'] >= 9000 or (cur_map_total + dur) <= this_map_budget:
                            selected_items.append(item)
                            cur_map_total += dur
                        elif item['priority'] >= 5000 and (cur_map_total + dur) <= this_map_budget * 1.12:
                            # крупный тимфайт чуть вылез за бюджет — лучше +12% хронометража, чем пропустить драку
                            selected_items.append(item)
                            cur_map_total += dur

                selected_items.sort(key=lambda x: x['range'][0])
                for it in selected_items:
                    all_story_segments.append(it['range'])
                    story_priorities.append(it['priority'])

            # Границы по речи: сначала быстрый Silero VAD по аудио в памяти (15-30x быстрее Whisper),
            # при недоступности VAD — откат на Whisper по коротким окнам.
            phrases = []
            if (all_story_segments or teaser_segments) and WHISPER_AVAILABLE:
                check_cancelled()
                self.set_progress(32.0, "Поиск пауз речи на границах склеек (Silero VAD)...")
                all_for_speech = teaser_segments + all_story_segments
                windows = build_speech_boundary_windows(all_for_speech, total_video_dur)
                self.log(f"[РЕЧЬ] Проверяю границы {len(all_for_speech)} кусков ({len(windows)} окон)...")
                phrases = detect_speech_intervals_vad(audio_16k_f32, windows, self.log)
                if phrases is None:
                    phrases = transcribe_speech_intervals(video_path, windows, self.log)
                if phrases:
                    moved = 0
                    if teaser_segments:
                        fixed_t = adjust_cuts_to_speech(teaser_segments, phrases, total_video_dur,
                                                        tail=1.0, max_back=2.5, max_fwd=8.0)
                        moved += sum(1 for (a, b), (c, d) in zip(teaser_segments, fixed_t)
                                     if abs(c - a) > 0.05 or abs(d - b) > 0.05)
                        teaser_segments = fixed_t
                    fixed = adjust_cuts_to_speech(all_story_segments, phrases, total_video_dur)
                    for (os_, oe), (ns, ne) in zip(all_story_segments, fixed):
                        if abs(ns - os_) > 0.05 or abs(ne - oe) > 0.05:
                            moved += 1
                    merged_story = []
                    merged_prio = []
                    for (s, e), pr in zip(fixed, story_priorities):
                        # Если между сценами после подтяжки речи осталось <= 6 с — не делаем рваную склейку
                        if merged_story and s <= merged_story[-1][1] + 6.0:
                            merged_story[-1][1] = max(merged_story[-1][1], e)
                            merged_prio[-1] = max(merged_prio[-1], pr)
                        else:
                            merged_story.append([s, e])
                            merged_prio.append(pr)
                    all_story_segments = merged_story
                    story_priorities = merged_prio
                    self.log(f"[РЕЧЬ] Поправлено кусков: {moved}, после склейки: {len(all_story_segments)}.")

            # Финальная проверка хронометража: мягкий запас +10%, и при переборе выкидываем
            # только самые низкоприоритетные филлер-сцены (никогда не отрубаем трон и ключевые файты!)
            teaser_total_s = sum(e - s for s, e in teaser_segments)
            if not is_legacy_mode and all_story_segments:
                allowed_story_s = max(60.0, total_target_sec * 1.10 - teaser_total_s)
                cur_story_s = sum(e - s for s, e in all_story_segments)
                if cur_story_s > allowed_story_s:
                    # Удаляем сцены с минимальным приоритетом (< 5000), пока не влезем в лимит
                    order = sorted(range(len(all_story_segments)), key=lambda idx: story_priorities[idx])
                    dropped = set()
                    for idx in order:
                        if cur_story_s <= allowed_story_s:
                            break
                        if story_priorities[idx] >= 5000:
                            break
                        cur_story_s -= (all_story_segments[idx][1] - all_story_segments[idx][0])
                        dropped.add(idx)
                    if dropped:
                        all_story_segments = [seg for idx, seg in enumerate(all_story_segments) if idx not in dropped]
                        self.log(f"[БАЛАНС] Убрано {len(dropped)} второстепенных сцен для удержания хронометража (файты и трон сохранены).")

            total_s = teaser_total_s + sum(e - s for s, e in all_story_segments)
            self.log("=" * 60)
            self.log(f"ВСЕ КАРТЫ СОБРАНЫ: {len(all_story_segments)} сцен. Хронометраж: {int(total_s//60)} мин ({int(total_s//3600)}ч {int((total_s%3600)//60)}м).")

            active_rms = rms_values[rms_values > 50.0]
            stream_rms = float(np.median(active_rms)) if len(active_rms) else None

            # 7. Своё интро готовим ДО расчёта рекламы, чтобы точно знать его длительность
            # и учитывать сдвиг таймлайна в temp_concat_video
            will_have_second_pass = do_chat or do_overlay or bool(blur_zones) or (snap.ad_cut_on and bool(snap.ad_cut_times) and os.path.exists(snap.ad_cut_file))
            slice_crf = 18 if will_have_second_pass else 22
            do_tg_intro = snap.custom_intro_on
            intro_dur = 0.0
            if do_tg_intro:
                if dry_run:
                    intro_src = snap.custom_intro_file
                    if intro_src and os.path.exists(intro_src):
                        intro_dur = probe_media(self.ffmpeg_bin, intro_src)[4] or 0.0
                        intro_dur = round(float(intro_dur) * 60.0) / 60.0 if intro_dur else 0.0
                    else:
                        do_tg_intro = False
                else:
                    os.makedirs(temp_clips_dir, exist_ok=True)
                    self.log("[ИНТРО] Готовлю своё интро...")
                    try:
                        intro_dur = self.prepare_intro_clip(
                            os.path.join(temp_clips_dir, "custom_intro.mkv"),
                            target_rms=stream_rms,
                            src_override=snap.custom_intro_file,
                            ref_video=video_path,
                            crf=slice_crf,
                        ) or 0.0
                    except CancelledError:
                        raise
                    except Exception as e:
                        self.log(f"[ИНТРО] Не подготовилось, пропускаю: {e}")
                        do_tg_intro = False
                if do_tg_intro and intro_dur > 0:
                    total_s += intro_dur

            # 8. Реклама в готовый ролик: один или несколько таймингов, поиск ближайшей паузы ±30с
            # Тайминги считаются уже по реальному таймлайну temp_concat_video (с учётом интро)
            ad_cut_points = []
            ad_cut_dur = 0.0
            ad_cut_has_audio = False
            ad_gain = 1.0
            ad_req_times = list(snap.ad_cut_times)
            ad_cut_file = snap.ad_cut_file
            if snap.ad_cut_on and ad_req_times and os.path.exists(ad_cut_file):
                _, _, _, ad_cut_has_audio, raw_ad_dur = probe_media(self.ffmpeg_bin, ad_cut_file)
                ad_cut_dur = round(float(raw_ad_dur) * 60.0) / 60.0 if raw_ad_dur else 0.0
                if ad_cut_has_audio and stream_rms:
                    ad_rms = measure_audio_rms(ad_cut_file, self.ffmpeg_bin, max_sec=60)
                    ad_gain = match_volume_gain(stream_rms, ad_rms)
                    if abs(ad_gain - 1.0) > 0.08:
                        self.log(f"[РЕКЛАМА] Выровнял громкость рекламы под стрим (x{ad_gain:.2f}).")

                base_dur_out = total_s  # уже включает intro_dur
                intro_s = teaser_total_s
                intro_e = teaser_total_s + intro_dur
                all_out_segs = teaser_segments + all_story_segments

                for req_t in ad_req_times:
                    check_cancelled()
                    # Не режем само интро пополам: если тайминг попал в интро, сдвигаем сразу после него
                    if do_tg_intro and intro_dur > 0 and intro_s <= req_t <= intro_e:
                        self.log(f"[РЕКЛАМА] {format_time_hms(req_t)} попадает на интро — переношу после интро ({format_time_hms(intro_e + 1.0)}).")
                        req_t = intro_e + 1.0
                    if req_t <= 1.0 or req_t >= base_dur_out - 1.0:
                        self.log(f"[РЕКЛАМА] Тайминг {format_time_hms(req_t)} за пределами ролика — пропуск.")
                        continue
                    # Переводим время в temp_concat_video во время без интро -> затем в время исходного VOD
                    no_intro_t = req_t - intro_dur if (do_tg_intro and intro_dur > 0 and req_t > intro_e) else req_t
                    src_t = output_to_source_time(all_out_segs, no_intro_t)
                    if src_t is None:
                        continue
                    ad_win = [(max(0.0, src_t - 35.0), min(total_video_dur, src_t + 35.0))]
                    ad_phrases = detect_speech_intervals_vad(audio_16k_f32, ad_win)
                    if ad_phrases is None:
                        ad_phrases = transcribe_speech_intervals(video_path, ad_win, self.log)
                    best_src = find_nearest_silence(src_t, ad_phrases, 0.0, total_video_dur, search_radius=30.0)
                    if best_src is None:
                        self.log(f"[РЕКЛАМА] Около {format_time_hms(req_t)} (±30с) стример говорит без пауз — пропуск.")
                        continue
                    shift_s = best_src - src_t
                    chosen_out = max(1.0, min(base_dur_out - 1.0, req_t + shift_s))
                    if do_tg_intro and intro_dur > 0 and intro_s <= chosen_out <= intro_e:
                        chosen_out = min(base_dur_out - 1.0, intro_e + 0.5)
                    # Квантуем точку вставки к 1/60 с для точного совпадения видеокадра и аудиосэмпла
                    chosen_out = round(chosen_out * 60.0) / 60.0
                    if ad_cut_points and chosen_out - ad_cut_points[-1] < 15.0:
                        continue
                    ad_cut_points.append(chosen_out)
                    total_s += (ad_cut_dur or 0.0)
                    if abs(shift_s) < 0.2:
                        self.log(f"[РЕКЛАМА] Тишина — ставлю ролик на {format_time_hms(chosen_out)}.")
                    else:
                        self.log(f"[РЕКЛАМА] Сдвинул на ближайшую паузу ({shift_s:+.1f}с) -> {format_time_hms(chosen_out)}.")

            if dry_run:
                self.log("=" * 60)
                self.log("[ПЛАН НАРЕЗКИ — БЕЗ РЕНДЕРА]")
                self.log(f"Тизер: {len(teaser_segments)} фрагм. ({int(teaser_total_s)} с)")
                for i, (s, e) in enumerate(teaser_segments, 1):
                    self.log(f"  Хук #{i}: {format_time_hms(s)} -> {format_time_hms(e)} ({int(e - s)} с)")
                if do_tg_intro and intro_dur > 0:
                    self.log(f"Своё интро: после хука ({intro_dur:.1f} с)")
                self.log(f"Основной монтаж: {len(all_story_segments)} сцен")
                for i, (s, e) in enumerate(all_story_segments, 1):
                    self.log(f"  Сцена #{i:02d}: {format_time_hms(s)} -> {format_time_hms(e)} ({int(e - s)} с)")
                if ad_cut_points:
                    self.log("Реклама: " + ", ".join(format_time_hms(t) for t in ad_cut_points))
                self.log(f"Итоговый хронометраж: {int(total_s // 60)} мин ({int(total_s // 3600)}ч {int((total_s % 3600) // 60)}м)")
                self.log("=" * 60)
                self.root.after(0, lambda: messagebox.showinfo(
                    "План нарезки",
                    f"Сцен: {len(all_story_segments)} (+ хук {len(teaser_segments)})\n"
                    f"Итоговый хронометраж: {int(total_s // 60)} мин ({int(total_s // 3600)}ч {int((total_s % 3600) // 60)}м)\n"
                    f"Подробности в консоли событий."
                ))
                return

            os.makedirs(temp_clips_dir, exist_ok=True)
            if do_chat: os.makedirs(temp_chat_clips_dir, exist_ok=True)

            clip_names = []
            chat_clip_names = []

            self.log("Покадрово точная нарезка (Frame-Accurate) с плавными переходами...")

            vid_w, vid_h, _, _, _ = probe_media(self.ffmpeg_bin, video_path)
            vid_w, vid_h = vid_w or 1920, vid_h or 1080
            teaser_cam_vf = ""
            teaser_blur_zones = []
            if snap.teaser_cam_on:
                tx, ty, tw_, th_ = snap.teaser_cam_box
                if tw_ > 40 and th_ > 40:
                    teaser_cam_vf = (f"crop={tw_}:{th_}:{tx}:{ty},"
                                     f"scale={vid_w}:{vid_h}:force_original_aspect_ratio=increase,"
                                     f"crop={vid_w}:{vid_h},setsar=1,")
                    self.log(f"[ХУК] Крупный план вебки: {tw_}x{th_} в {tx},{ty}")
                    # Зоны размытия, попадающие внутрь вебки, применяем ДО кропа и зума,
                    # чтобы размытие точно закрывало логотип/цензуру на приближенной вебке в хуке
                    for (bx, by, bw, bh) in blur_zones:
                        bx_c = max(0, min(vid_w - 8, int(bx)))
                        by_c = max(0, min(vid_h - 8, int(by)))
                        bw_c = max(8, min(vid_w - bx_c, int(bw)))
                        bh_c = max(8, min(vid_h - by_c, int(bh)))
                        if bx_c < tx + tw_ and tx < bx_c + bw_c and by_c < ty + th_ and ty < by_c + bh_c:
                            teaser_blur_zones.append((bx_c, by_c, bw_c, bh_c))
                    if teaser_blur_zones:
                        self.log(f"[ХУК] Начальная нарезка: размытие применено до зума вебки ({len(teaser_blur_zones)} обл.).")

            all_cut_segs = teaser_segments + all_story_segments
            n_cuts = len(all_cut_segs)
            workers = 1 if use_qsv(self.ffmpeg_bin) else min(3, max(1, (os.cpu_count() or 2) // 2))
            if workers > 1 and n_cuts > 1:
                self.log(f"[НАРЕЗКА] Параллельная нарезка {n_cuts} кусков в {workers} потоках...")

            def _cut_one(tidx, ts, te):
                check_cancelled()
                fn = f"cut_{tidx:04d}.mkv"
                dur = te - ts

                is_cam_teaser = bool(teaser_cam_vf and tidx < len(teaser_segments))
                cam_prefix = teaser_cam_vf if is_cam_teaser else ""
                base_vf = cam_prefix + f"setsar=1,format=yuv420p,{_COLOR_VF},setpts=PTS-STARTPTS"
                base_af = "asetpts=PTS-STARTPTS,aresample=44100:first_pts=0"

                # Плавное микро-затухание по краям каждого отрезка
                if do_smooth and dur > 1.2:
                    base_vf += f",fade=t=in:st=0:d=0.18,fade=t=out:st={dur - 0.18:.2f}:d=0.18"
                    base_af += f",afade=t=in:st=0:d=0.15,afade=t=out:st={dur - 0.15:.2f}:d=0.15"

                if is_cam_teaser and teaser_blur_zones:
                    fc_parts = []
                    t_cur = "0:v"
                    for bi, (bx_c, by_c, bw_c, bh_c) in enumerate(teaser_blur_zones):
                        t_nxt = f"tb{bi}"
                        fc_parts.extend(_blur_box_chains(t_cur, t_nxt, bx_c, by_c, bw_c, bh_c, tag=f"tmb{bi}"))
                        t_cur = t_nxt
                    fc_parts.append(f"[{t_cur}]{base_vf}[v_out]")
                    slice_enc_args = [
                        "-filter_complex", ";".join(fc_parts),
                        "-map", "[v_out]", "-map", "0:a:0?",
                        "-af", base_af,
                        *video_enc_args(self.ffmpeg_bin, "ultrafast", slice_crf, 60),
                        *_COLOR_ARGS,
                        "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
                    ]
                else:
                    slice_enc_args = [
                        "-vf", base_vf,
                        "-af", base_af,
                        *video_enc_args(self.ffmpeg_bin, "ultrafast", slice_crf, 60),
                        *_COLOR_ARGS,
                        "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
                    ]

                cmd_cut = [self.ffmpeg_bin, "-y", "-ss", str(ts), "-to", str(te), "-i", video_path] + slice_enc_args + [os.path.join(temp_clips_dir, fn)]
                res_cut = ffmpeg_run(cmd_cut, self.ffmpeg_bin, self.log)
                if res_cut.returncode != 0:
                    raise RuntimeError(f"Кусок {fn} не вырезался:\n{res_cut.stderr.strip()[-300:]}")

                cfn = None
                if do_chat:
                    cfn = f"chat_{tidx:04d}{chat_ext}"
                    if chat_has_alpha:
                        chat_vf = "format=rgba,setpts=PTS-STARTPTS"
                        if do_smooth and dur > 1.2:
                            chat_vf += f",fade=t=in:st=0:d=0.18:alpha=1,fade=t=out:st={dur - 0.18:.2f}:d=0.18:alpha=1"
                        cmd_ccut = [self.ffmpeg_bin, "-y", "-ss", str(ts), "-to", str(te), "-i", chat_video_path,
                                    "-vf", chat_vf, "-c:v", "qtrle", "-pix_fmt", "rgba", "-r", "30",
                                    "-an", os.path.join(temp_chat_clips_dir, cfn)]
                    else:
                        chat_vf = "setpts=PTS-STARTPTS"
                        if do_smooth and dur > 1.2:
                            chat_vf += f",fade=t=in:st=0:d=0.18,fade=t=out:st={dur - 0.18:.2f}:d=0.18"
                        cmd_ccut = [self.ffmpeg_bin, "-y", "-ss", str(ts), "-to", str(te), "-i", chat_video_path,
                                    "-vf", chat_vf] + video_enc_args(self.ffmpeg_bin, "ultrafast", 22, 60) + [
                                    "-an", os.path.join(temp_chat_clips_dir, cfn)]
                    res_ccut = ffmpeg_run(cmd_ccut, self.ffmpeg_bin, self.log)
                    if res_ccut.returncode != 0:
                        raise RuntimeError(f"Чат {cfn} не вырезался:\n{res_ccut.stderr.strip()[-300:]}")
                return tidx, fn, cfn

            cut_results = {}
            cut_t0 = time.time()
            self.set_progress(40.0, f"Нарезка кусков: 0/{n_cuts}")
            if workers > 1 and n_cuts > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_cut_one, i, ts, te) for i, (ts, te) in enumerate(all_cut_segs)]
                    done_cnt = 0
                    for fut in as_completed(futs):
                        tidx, fn, cfn = fut.result()
                        cut_results[tidx] = (fn, cfn)
                        done_cnt += 1
                        el = max(0.1, time.time() - cut_t0)
                        eta = (el / done_cnt) * (n_cuts - done_cnt)
                        self.set_progress(40.0 + 30.0 * (done_cnt / max(1, n_cuts)),
                                          f"Нарезка кусков: {done_cnt}/{n_cuts}", eta)
                        if done_cnt % 5 == 0 or done_cnt == n_cuts:
                            self.log(f"[НАРЕЗКА] Готово кусков: {done_cnt}/{n_cuts}")
            else:
                for i, (ts, te) in enumerate(all_cut_segs):
                    tidx, fn, cfn = _cut_one(i, ts, te)
                    cut_results[tidx] = (fn, cfn)
                    done_cnt = i + 1
                    el = max(0.1, time.time() - cut_t0)
                    eta = (el / done_cnt) * (n_cuts - done_cnt)
                    self.set_progress(40.0 + 30.0 * (done_cnt / max(1, n_cuts)),
                                      f"Нарезка кусков: {done_cnt}/{n_cuts}", eta)
                    if done_cnt % 5 == 0 or done_cnt == n_cuts:
                        self.log(f"[НАРЕЗКА] Готово кусков: {done_cnt}/{n_cuts}")

            for i in range(n_cuts):
                fn, cfn = cut_results[i]
                clip_names.append(fn)
                if do_chat and cfn:
                    chat_clip_names.append(cfn)

            if do_tg_intro:
                clip_names.insert(len(teaser_segments), "custom_intro.mkv")
                if do_chat:
                    # Пустой кусок чата ровно на длину интро с тем же размером и fps, что и видео чата,
                    # чтобы concat -c copy не ломал синхронизацию чата после интро
                    ch_w, ch_h_src, _, _, _ = probe_media(self.ffmpeg_bin, chat_video_path)
                    ch_w, ch_h_src = ch_w or 340, ch_h_src or 550
                    cfn = f"chat_custom_intro{chat_ext}"
                    if chat_has_alpha:
                        ci_cmd = [
                            self.ffmpeg_bin, "-y", "-f", "lavfi",
                            "-i", f"color=c=black@0.0:s={ch_w}x{ch_h_src}:r=30:d={intro_dur:.4f}",
                            "-vf", "format=rgba,setpts=PTS-STARTPTS",
                            "-c:v", "qtrle", "-pix_fmt", "rgba",
                            "-an", os.path.join(temp_chat_clips_dir, cfn),
                        ]
                    else:
                        ci_cmd = (
                            [self.ffmpeg_bin, "-y", "-f", "lavfi",
                             "-i", f"color=c=black:s={ch_w}x{ch_h_src}:r=60:d={intro_dur:.4f}",
                             "-vf", "format=yuv420p,setpts=PTS-STARTPTS"] +
                            video_enc_args(self.ffmpeg_bin, "ultrafast", 22, 60) + [
                             "-an", os.path.join(temp_chat_clips_dir, cfn)]
                        )
                    r_ci = ffmpeg_run(ci_cmd, self.ffmpeg_bin, self.log)
                    if r_ci.returncode != 0:
                        self.log("[ЧАТ] Не удалось собрать паузу чата под интро — чат отключён.")
                        do_chat = False
                    else:
                        chat_clip_names.insert(len(teaser_segments), cfn)
                self.log(f"[ИНТРО] Вставлено после хука (после {len(teaser_segments)} роликов), длина {intro_dur:.1f} с.")

            self.set_progress(72.0, "Склейка фрагментов (-c copy)...")
            _write_concat_list(temp_list, clip_names)
            cmd_concat = [self.ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", os.path.abspath(temp_concat_video)]
            res_c = _run_tracked(cmd_concat, cwd=temp_clips_dir)
            if res_c.returncode != 0: raise RuntimeError(f"Ошибка склейки фрагментов:\n{res_c.stderr[-300:]}")

            if do_chat:
                _write_concat_list(temp_chat_list, chat_clip_names)
                cmd_cconcat = [self.ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", "list_chat.txt", "-c", "copy", os.path.abspath(temp_concat_chat)]
                res_cc = _run_tracked(cmd_cconcat, cwd=temp_chat_clips_dir)
                if res_cc.returncode != 0: raise RuntimeError(f"Ошибка склейки чата:\n{res_cc.stderr[-300:]}")

            # 4. Цензура матов
            if do_censor:
                self.set_progress(75.0, "Цензура матов (Whisper)...")
                self.log("=" * 60)
                clean_audio_wav, muted_count = self.mute_audio_data(temp_concat_video, swears_file)

            # 5. ФИНАЛЬНЫЙ РЕНДЕР
            self.set_progress(80.0, "Финальный рендер видео...")
            self.log("=" * 60)
            self.log("ФИНАЛЬНЫЙ РЕНДЕР: наложение слоев и экспорт в MP4...")

            inputs = ["-i", temp_concat_video]
            filter_chains = []
            cur_v = "0:v"
            # На время интро скрываем чат и баннер, чтобы они не перекрывали само интро
            intro_enable = ""
            if do_tg_intro and intro_dur > 0:
                intro_enable = f":enable='not(between(t,{teaser_total_s:.3f},{teaser_total_s + intro_dur:.3f}))'"

            # Сначала размываем области исходного видео, затем баннер, и поверх всего — чат.
            # Если хук взят крупным планом с вебки, размытие для хука уже наложено ДО зума в _cut_one.
            if blur_zones:
                if teaser_cam_vf and teaser_total_s > 0:
                    blur_start = teaser_total_s + (intro_dur if (do_tg_intro and intro_dur > 0) else 0.0)
                    blur_enable = f":enable='gte(t,{blur_start:.3f})'"
                else:
                    blur_enable = intro_enable
                for bi, (bx, by, bw, bh) in enumerate(blur_zones):
                    bx_c = max(0, min(vid_w - 8, int(bx)))
                    by_c = max(0, min(vid_h - 8, int(by)))
                    bw_c = max(8, min(vid_w - bx_c, int(bw)))
                    bh_c = max(8, min(vid_h - by_c, int(bh)))
                    next_v = f"v_blur_{bi}"
                    filter_chains.extend(_blur_box_chains(
                        cur_v, next_v, bx_c, by_c, bw_c, bh_c, tag=f"mb{bi}", enable_expr=blur_enable
                    ))
                    cur_v = next_v
                self.log(f"[РАЗМЫТИЕ] Применено областей размытия: {len(blur_zones)} шт.")

            if do_overlay:
                bx, by, bw, bh = snap.banner_box

                real_png = remove_fake_checkerboard_transparency(png_overlay, self.log)
                logo_idx = inputs.count("-i")
                inputs.extend(["-i", real_png])

                target_w = int(bw * 1.5)
                target_h = int(bh * 1.5)
                cx_pt = bx + bw // 2
                cy_pt = by + bh // 2
                pos_x = max(0, min(vid_w - target_w, cx_pt - target_w // 2))
                pos_y = max(0, min(vid_h - target_h, cy_pt - target_h // 2))

                self.log(f"[ОВЕРЛЕЙ 1.5x] Баннер {bw}x{bh} -> Закрываем оверлеем {target_w}x{target_h} px в X={pos_x}, Y={pos_y}")

                filter_chains.append(f"[{logo_idx}:v]scale={target_w}:{target_h}[logo]")
                filter_chains.append(f"[{cur_v}][logo]overlay={pos_x}:{pos_y}{intro_enable}[v_out]")
                cur_v = "v_out"

            if do_chat and os.path.exists(temp_concat_chat):
                chat_idx = inputs.count("-i")
                inputs.extend(["-i", temp_concat_chat])
                cx, cy, cw, ch_h = snap.chat_box

                filter_chains.append(f"[{chat_idx}:v]scale={cw}:{ch_h}[chat_scaled]")
                filter_chains.append(f"[{cur_v}][chat_scaled]overlay={cx}:{cy}{intro_enable}[v_chat]")
                cur_v = "v_chat"

            if clean_audio_wav and os.path.exists(clean_audio_wav):
                aud_idx = inputs.count("-i")
                inputs.extend(["-i", clean_audio_wav])
                audio_src = f"{aud_idx}:a:0"
            else:
                audio_src = "0:a:0"

            audio_delay_ms = snap.audio_delay_ms

            audio_filter = "aresample=44100:async=1000:first_pts=0"
            if audio_delay_ms > 0:
                audio_filter += f",adelay={audio_delay_ms}|{audio_delay_ms}"
            elif audio_delay_ms < 0:
                trim_s = abs(audio_delay_ms) / 1000.0
                audio_filter = f"atrim=start={trim_s:.3f},asetpts=PTS-STARTPTS," + audio_filter

            enc_flags = video_enc_args(self.ffmpeg_bin, "ultrafast", 22, 60)

            # вставка рекламы в готовый ролик (1 или несколько точек, один проход кодирования)
            if ad_cut_points:
                W, H, _, _, _ = probe_media(self.ffmpeg_bin, temp_concat_video)
                W, H = W or 1920, H or 1080
                ad_idx = inputs.count("-i")
                inputs.extend(["-i", ad_cut_file])
                if ad_cut_has_audio:
                    ad_a_idx = ad_idx
                else:
                    ad_a_idx = inputs.count("-i")
                    inputs.extend(["-f", "lavfi", "-t", f"{(ad_cut_dur or 1.0):.4f}", "-i", "anullsrc=r=44100:cl=stereo"])

                n_ads = len(ad_cut_points)
                n_parts = n_ads + 1
                v_splits = "".join(f"[adt{k}]" for k in range(n_parts))
                filter_chains.append(f"[{cur_v}]fps=60,setsar=1,format=yuv420p,{_COLOR_VF},split={n_parts}{v_splits}")
                for k in range(n_parts):
                    if k == 0:
                        t_expr = f"trim=0:{ad_cut_points[0]:.4f}"
                    elif k == n_ads:
                        t_expr = f"trim=start={ad_cut_points[-1]:.4f}"
                    else:
                        t_expr = f"trim=start={ad_cut_points[k - 1]:.4f}:end={ad_cut_points[k]:.4f}"
                    filter_chains.append(f"[adt{k}]{t_expr},setpts=PTS-STARTPTS[adp{k}]")

                ad_dur_safe = ad_cut_dur if (ad_cut_dur and ad_cut_dur > 0.05) else 0.0
                ad_v_trim = f",trim=0:{ad_dur_safe:.4f}" if ad_dur_safe else ""
                ad_v_base = (
                    f"[{ad_idx}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,"
                    f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps=60,format=yuv420p,{_COLOR_VF}"
                    f"{ad_v_trim},setpts=PTS-STARTPTS"
                )
                if n_ads == 1:
                    filter_chains.append(ad_v_base + "[adv0]")
                else:
                    adv_labels = "".join(f"[adv{k}]" for k in range(n_ads))
                    filter_chains.append(ad_v_base + f",split={n_ads}{adv_labels}")

                v_concat_in = "".join(f"[adp{k}][adv{k}]" for k in range(n_ads)) + f"[adp{n_ads}]"
                filter_chains.append(f"{v_concat_in}concat=n={n_ads * 2 + 1}:v=1:a=0[v_ad]")
                cur_v = "v_ad"

            if filter_chains:
                if ad_cut_points:
                    fmt = "aformat=sample_fmts=fltp:channel_layouts=stereo"
                    ad_dur_safe = ad_cut_dur if (ad_cut_dur and ad_cut_dur > 0.05) else 0.0
                    n_ads = len(ad_cut_points)
                    n_parts = n_ads + 1
                    a_splits = "".join(f"[aat{k}]" for k in range(n_parts))
                    filter_chains.append(f"[{audio_src}]{audio_filter},{fmt},asplit={n_parts}{a_splits}")
                    for k in range(n_parts):
                        if k == 0:
                            seg_d = ad_cut_points[0]
                            filter_chains.append(
                                f"[aat0]atrim=0:{seg_d:.4f},asetpts=PTS-STARTPTS,"
                                f"apad=whole_dur={seg_d:.4f}[apa0]"
                            )
                        elif k == n_ads:
                            filter_chains.append(
                                f"[aat{k}]atrim=start={ad_cut_points[-1]:.4f},asetpts=PTS-STARTPTS[apa{k}]"
                            )
                        else:
                            seg_d = max(0.05, ad_cut_points[k] - ad_cut_points[k - 1])
                            filter_chains.append(
                                f"[aat{k}]atrim=start={ad_cut_points[k - 1]:.4f}:end={ad_cut_points[k]:.4f},"
                                f"asetpts=PTS-STARTPTS,apad=whole_dur={seg_d:.4f}[apa{k}]"
                            )

                    # звук рекламы подрезаем и добиваем тишиной ровно до длины её видео,
                    # иначе после вставки всё съезжает
                    vol_part = f",volume={ad_gain:.3f}" if abs(ad_gain - 1.0) > 0.08 else ""
                    ad_a_base = f"[{ad_a_idx}:a]asetpts=PTS-STARTPTS,aresample=44100,{fmt}{vol_part}"
                    if ad_dur_safe:
                        ad_a_base += f",atrim=0:{ad_dur_safe:.4f},apad=whole_dur={ad_dur_safe:.4f}"
                    if n_ads == 1:
                        filter_chains.append(ad_a_base + "[aada0]")
                    else:
                        ada_labels = "".join(f"[aada{k}]" for k in range(n_ads))
                        filter_chains.append(ad_a_base + f",asplit={n_ads}{ada_labels}")

                    a_concat_in = "".join(f"[apa{k}][aada{k}]" for k in range(n_ads)) + f"[apa{n_ads}]"
                    filter_chains.append(f"{a_concat_in}concat=n={n_ads * 2 + 1}:v=0:a=1[a_out]")
                else:
                    filter_chains.append(f"[{audio_src}]{audio_filter}[a_out]")
                cmd_final = [self.ffmpeg_bin, "-y"] + inputs + [
                    "-filter_complex", ";".join(filter_chains),
                    "-map", f"[{cur_v}]",
                    "-map", "[a_out]",
                ] + enc_flags + [
                    "-c:a", "aac", "-b:a", "192k",
                    "-shortest", output_path
                ]
                run_ffmpeg_with_progress(
                    cmd_final, total_s, self.log,
                    progress_cb=lambda frac, fps_s, eta: self.set_progress(
                        80.0 + 18.0 * frac, f"Финальный рендер: {frac * 100:.0f}% ({fps_s} FPS)", eta
                    ),
                )
            else:
                cmd_mux = [
                    self.ffmpeg_bin, "-y", "-i", temp_concat_video
                ]
                if clean_audio_wav and os.path.exists(clean_audio_wav):
                    cmd_mux.extend(["-i", clean_audio_wav, "-map", "0:v:0", "-map", "1:a:0"])
                else:
                    cmd_mux.extend(["-map", "0:v:0", "-map", "0:a:0"])

                cmd_mux.extend([
                    "-af", audio_filter,
                    "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k",
                    "-shortest", output_path
                ])
                res_m = _run_tracked(cmd_mux)
                if res_m.returncode != 0: raise RuntimeError(f"FFmpeg ошибка:\n{res_m.stderr[-300:]}")

            if not os.path.exists(output_path) or os.path.getsize(output_path) < 10000:
                raise RuntimeError(f"Файл не был создан! Проверьте путь сохранения: {output_path}")

            # Генерация текстового файла с таймкодами и склейками
            report_file = os.path.splitext(output_path)[0] + "_таймкоды_и_склейки.txt"
            inserts = []
            if do_tg_intro and intro_dur > 0:
                inserts.append((teaser_total_s, intro_dur))
            for ad_pt in ad_cut_points:
                ad_pos0 = ad_pt - (intro_dur if (do_tg_intro and ad_pt >= teaser_total_s + intro_dur) else 0.0)
                inserts.append((max(0.0, ad_pos0), ad_cut_dur or 0.0))
            saved_report = generate_cuts_report(report_file, teaser_segments, all_story_segments,
                                                output_path, inserts=inserts)
            if saved_report:
                self.log(f"[ОТЧЕТ] Текстовый файл со склейками сохранен: {os.path.basename(saved_report)}")

            tg_saved_files = []
            if do_tg_full and parsed_maps_info:
                tg_saved_files = export_full_maps_for_telegram(
                    self.ffmpeg_bin, video_path, output_path, parsed_maps_info,
                    limit_label=tg_full_limit, log=self.log,
                )

            self.log("=" * 60)
            self.log(f"[УСПЕХ] Ролик успешно смонтирован: {output_path}")
            tg_note = f"\nПолных каток для ТГ (без цензуры): {len(tg_saved_files)} шт." if tg_saved_files else ""
            self.root.after(0, lambda note=tg_note: messagebox.showinfo(
                "Успех!", 
                f"Ролик готов!\nХронометраж: {int(total_s//60)} мин ({int(total_s//3600)}ч {int((total_s%3600)//60)}м)\nФайл с таймкодами и склейками сохранен рядом с видео!{note}"
            ))

        except CancelledError:
            self.log("[СИСТЕМА] Монтаж остановлен пользователем.")
        except Exception as e:
            err_msg = str(e)
            self.log(f"[ОШИБКА] {err_msg}")
            self.root.after(0, lambda msg=err_msg: messagebox.showerror("Ошибка", msg))

        finally:
            if clean_audio_wav and os.path.exists(clean_audio_wav):
                try: os.remove(clean_audio_wav)
                except Exception: pass
            shutil.rmtree(job_dir, ignore_errors=True)
            self.root.after(0, self.set_busy, False)

    # ---------------- ВКЛАДКА 2: РЕАКЦИИ / КЕЙСЫ / IRL ----------------
    def build_react_tab(self):
        f_box = ttk.LabelFrame(self.tab_react, text=" 1. Исходные файлы ", padding="8")
        f_box.pack(fill=tk.X, pady=3)

        ttk.Label(f_box, text="Видео стрима:").grid(row=0, column=0, sticky=tk.W)
        self.react_input_entry = ttk.Entry(f_box, width=55)
        self.react_input_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_react_input).grid(row=0, column=2)

        ttk.Label(f_box, text="Видео чата (опционально):").grid(row=1, column=0, sticky=tk.W)
        self.react_chat_vid_entry = ttk.Entry(f_box, width=55)
        self.react_chat_vid_entry.grid(row=1, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_react_chat_vid).grid(row=1, column=2)

        ttk.Label(f_box, text="Куда сохранить:").grid(row=2, column=0, sticky=tk.W)
        self.react_output_entry = ttk.Entry(f_box, width=55)
        self.react_output_entry.grid(row=2, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_react_output).grid(row=2, column=2)
        f_box.columnconfigure(1, weight=1)

        chat_box = ttk.LabelFrame(self.tab_react, text=" 2. Позиция чата Twitch на экране ", padding="6")
        chat_box.pack(fill=tk.X, pady=3)

        ch_r = ttk.Frame(chat_box)
        ch_r.pack(fill=tk.X, pady=2)
        self.react_use_chat_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ch_r, text="Накладывать чат", variable=self.react_use_chat_var).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(ch_r, text="🔍 Указать положение на кадре (мышкой)", command=lambda: self.open_interactive_chat_selector(is_react=True)).pack(side=tk.LEFT, padx=(0, 15))

        ttk.Label(ch_r, text="X:").pack(side=tk.LEFT)
        self.react_chat_x_entry = ttk.Entry(ch_r, width=5); self.react_chat_x_entry.insert(0, "35"); self.react_chat_x_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(ch_r, text="Y:").pack(side=tk.LEFT)
        self.react_chat_y_entry = ttk.Entry(ch_r, width=5); self.react_chat_y_entry.insert(0, "240"); self.react_chat_y_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(ch_r, text="W:").pack(side=tk.LEFT)
        self.react_chat_w_entry = ttk.Entry(ch_r, width=5); self.react_chat_w_entry.insert(0, "340"); self.react_chat_w_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(ch_r, text="H:").pack(side=tk.LEFT)
        self.react_chat_h_entry = ttk.Entry(ch_r, width=5); self.react_chat_h_entry.insert(0, "550"); self.react_chat_h_entry.pack(side=tk.LEFT, padx=(2, 10))

        banner_box = ttk.LabelFrame(self.tab_react, text=" 3. Закрытие баннера FONBET картинкой (1.5x) ", padding="6")
        banner_box.pack(fill=tk.X, pady=3)

        b_top = ttk.Frame(banner_box)
        b_top.pack(fill=tk.X, pady=2)
        self.react_use_overlay_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(b_top, text="Закрывать баннер (увеличение 1.5x)", variable=self.react_use_overlay_var).pack(side=tk.LEFT)

        b_file = ttk.Frame(banner_box)
        b_file.pack(fill=tk.X, pady=2)
        ttk.Label(b_file, text="Файл PNG:").pack(side=tk.LEFT)
        self.react_overlay_file_entry = ttk.Entry(b_file, width=48)
        self.react_overlay_file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Button(b_file, text="Обзор...", command=self.browse_react_overlay_file).pack(side=tk.LEFT)

        b_detect_row = ttk.Frame(banner_box)
        b_detect_row.pack(fill=tk.X, pady=3)
        ttk.Button(b_detect_row, text="🔍 Указать баннер мышкой", command=lambda: self.open_interactive_detector(self.react_input_entry.get(), is_react_tab=True)).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(b_detect_row, text="X:").pack(side=tk.LEFT)
        self.react_x_entry = ttk.Entry(b_detect_row, width=5); self.react_x_entry.insert(0, "1580"); self.react_x_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(b_detect_row, text="Y:").pack(side=tk.LEFT)
        self.react_y_entry = ttk.Entry(b_detect_row, width=5); self.react_y_entry.insert(0, "30"); self.react_y_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(b_detect_row, text="W:").pack(side=tk.LEFT)
        self.react_w_entry = ttk.Entry(b_detect_row, width=5); self.react_w_entry.insert(0, "290"); self.react_w_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(b_detect_row, text="H:").pack(side=tk.LEFT)
        self.react_h_entry = ttk.Entry(b_detect_row, width=5); self.react_h_entry.insert(0, "70"); self.react_h_entry.pack(side=tk.LEFT, padx=(2, 10))

        self.react_time_box = ttk.LabelFrame(self.tab_react, text=" 4. Отрезки времени на стриме (Фрагменты) ", padding="6")
        self.react_time_box.pack(fill=tk.X, pady=3)

        top_btn_bar = ttk.Frame(self.react_time_box)
        top_btn_bar.pack(fill=tk.X, pady=(0, 3))
        ttk.Button(top_btn_bar, text="➕ Добавить фрагмент", command=lambda: self.add_react_fragment("", "")).pack(side=tk.LEFT)
        ttk.Button(top_btn_bar, text="🎬 Весь файл", command=lambda: self.add_react_fragment("00:00:00", "")).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(top_btn_bar, text=" (например: кейсы 01:10:00 - 01:45:00, потом снова кейсы 03:20:00 - 03:55:00)", font=("Arial", 8, "italic"), foreground="#00aa00").pack(side=tk.LEFT, padx=10)

        self.react_frags_container = ttk.Frame(self.react_time_box)
        self.react_frags_container.pack(fill=tk.X)

        mode_box = ttk.LabelFrame(self.tab_react, text=" 5. Режим контента и правила ", padding="6")
        mode_box.pack(fill=tk.X, pady=3)

        m_row = ttk.Frame(mode_box)
        m_row.pack(fill=tk.X, pady=2)
        ttk.Label(m_row, text="Тип контента:").pack(side=tk.LEFT)
        self.react_mode_combo = ttk.Combobox(m_row, values=[
            "🎬 Реакция на видео (100% сохранение видео без пропусков)",
            "🎁 Открытие сундуков / кейсов (Динамично, без пауз)",
            "💬 Разговоры / Подкаст (Удаление донатов и затиший)"
        ], state="readonly", width=55)
        self.react_mode_combo.set("🎬 Реакция на видео (100% сохранение видео без пропусков)")
        self.react_mode_combo.pack(side=tk.LEFT, padx=(5, 10))

        self.react_cut_donations_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(mode_box, text="🚫 Вырезать чтение донатов во время паузы (по ключевым словам)", variable=self.react_cut_donations_var).pack(anchor=tk.W, pady=2)

        p_row = ttk.Frame(mode_box)
        p_row.pack(fill=tk.X, pady=2)
        ttk.Label(p_row, text="Макс. длительность паузы стримера:").pack(side=tk.LEFT)
        self.react_max_pause_spin = ttk.Spinbox(p_row, from_=3, to=60, width=5)
        self.react_max_pause_spin.set(10)
        self.react_max_pause_spin.pack(side=tk.LEFT, padx=5)
        ttk.Label(p_row, text="сек (все что дольше — обрезается, оставляя начало и конец реакции)").pack(side=tk.LEFT)

        self.btn_run_react = ttk.Button(self.tab_react, text="▶ СМОНТИРОВАТЬ ВСЕ ФРАГМЕНТЫ (С ЧАТОМ И БАННЕРОМ)", command=self.start_react_pipeline)
        self.btn_run_react.pack(fill=tk.X, pady=6, ipady=5)

    def add_react_fragment(self, start_time="00:00:00", end_time=""):
        row_frame = ttk.Frame(self.react_frags_container)
        row_frame.pack(fill=tk.X, pady=2)

        lbl = ttk.Label(row_frame, text=f"Фрагмент #{len(self.react_fragment_rows)+1}:", width=14, font=("Arial", 9, "bold"))
        lbl.pack(side=tk.LEFT)

        ttk.Label(row_frame, text="Начало:").pack(side=tk.LEFT)
        s_entry = ttk.Entry(row_frame, width=9)
        s_entry.insert(0, start_time or "00:00:00")
        s_entry.pack(side=tk.LEFT, padx=(3, 15))

        ttk.Label(row_frame, text="Конец:").pack(side=tk.LEFT)
        e_entry = ttk.Entry(row_frame, width=9)
        if end_time: e_entry.insert(0, end_time)
        e_entry.pack(side=tk.LEFT, padx=(3, 10))

        row_dict = {
            "frame": row_frame,
            "label": lbl,
            "start_entry": s_entry,
            "end_entry": e_entry
        }

        del_btn = ttk.Button(row_frame, text="❌", width=3, command=lambda: self.remove_react_fragment(row_dict))
        del_btn.pack(side=tk.LEFT)
        row_dict["del_btn"] = del_btn

        self.react_fragment_rows.append(row_dict)
        self.update_react_fragment_indices()

    def remove_react_fragment(self, row_dict):
        if row_dict in self.react_fragment_rows:
            row_dict["frame"].destroy()
            self.react_fragment_rows.remove(row_dict)
            self.update_react_fragment_indices()

    def update_react_fragment_indices(self):
        for idx, r in enumerate(self.react_fragment_rows):
            r["label"].config(text=f"Фрагмент #{idx+1}:")

    def browse_react_input(self):
        fn = filedialog.askopenfilename(title="Выберите видео реакции", filetypes=[("Видео", "*.mp4 *.mkv *.avi *.ts *.flv *.mov"), ("Все", "*.*")])
        if fn:
            self.react_input_entry.delete(0, tk.END); self.react_input_entry.insert(0, os.path.normpath(fn))
            d, b = os.path.split(fn); name, _ = os.path.splitext(b)
            self.react_output_entry.delete(0, tk.END); self.react_output_entry.insert(0, os.path.normpath(os.path.join(d, f"{name}_CLEAN_REACT.mp4")))
            self.save_settings()

    def browse_react_chat_vid(self):
        fn = filedialog.askopenfilename(title="Выберите видео чата", filetypes=[("Видео", "*.mp4 *.mov *.mkv *.webm"), ("Все", "*.*")])
        if fn:
            self.react_chat_vid_entry.delete(0, tk.END); self.react_chat_vid_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_react_output(self):
        fn = filedialog.asksaveasfilename(title="Сохранить как", defaultextension=".mp4", filetypes=[("MP4", "*.mp4")])
        if fn:
            self.react_output_entry.delete(0, tk.END); self.react_output_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_react_overlay_file(self):
        fn = filedialog.askopenfilename(title="Выберите PNG", filetypes=[("PNG", "*.png"), ("Все", "*.*")])
        if fn:
            self.react_overlay_file_entry.delete(0, tk.END); self.react_overlay_file_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def start_react_pipeline(self):
        self.save_settings()
        vid = self.react_input_entry.get().strip()
        chat_vid = self.react_chat_vid_entry.get().strip()
        out = self.react_output_entry.get().strip()
        sw_file = self.swears_file_entry.get().strip()
        png_file = self.react_overlay_file_entry.get().strip()

        if not vid or not os.path.exists(vid): messagebox.showerror("Ошибка", "Исходное видео не найдено!"); return
        if not out: messagebox.showerror("Ошибка", "Укажите путь сохранения!"); return
        if os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(vid)):
            messagebox.showerror("Ошибка", "Путь сохранения совпадает с исходным видео — выберите другой файл.")
            return
        if chat_vid and os.path.exists(chat_vid) and os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(chat_vid)):
            messagebox.showerror("Ошибка", "Путь сохранения совпадает с видео чата — выберите другой файл.")
            return

        parsed_fragments = []
        for r in self.react_fragment_rows:
            st = parse_time_str(r['start_entry'].get().strip()) or 0.0
            et = parse_time_str(r['end_entry'].get().strip())
            parsed_fragments.append((st, et))

        if not parsed_fragments:
            messagebox.showerror("Ошибка", "Добавьте хотя бы один фрагмент!"); return

        max_pause_sec = float(self.react_max_pause_spin.get() or 10.0)
        cut_donations = self.react_cut_donations_var.get()
        mode_text = self.react_mode_combo.get()
        do_chat = self.react_use_chat_var.get() and chat_vid and os.path.exists(chat_vid)
        do_overlay = self.react_use_overlay_var.get() and png_file and os.path.exists(png_file)
        # Снимок всех Tk-полей строго на главном потоке
        do_react_censor = self.censor_after_cut_var.get() and bool(sw_file) and os.path.exists(sw_file)
        try:
            r_chat_box = (int(self.react_chat_x_entry.get()), int(self.react_chat_y_entry.get()),
                          int(self.react_chat_w_entry.get()), int(self.react_chat_h_entry.get()))
        except Exception:
            r_chat_box = (35, 240, 340, 550)
        try:
            r_banner_box = (int(self.react_x_entry.get()), int(self.react_y_entry.get()),
                            int(self.react_w_entry.get()), int(self.react_h_entry.get()))
        except Exception:
            r_banner_box = (1580, 30, 290, 70)

        self.set_busy(True)

        def worker():
            nonlocal do_chat, do_overlay
            job_dir = tempfile.mkdtemp(prefix="d2s_react_", dir=TEMP_DIR)
            temp_dir = os.path.join(job_dir, "clips")
            temp_list = os.path.join(temp_dir, "list.txt")
            temp_concat = os.path.join(job_dir, "react_concat.mkv")

            temp_chat_dir = os.path.join(job_dir, "chat_clips")
            temp_chat_list = os.path.join(temp_chat_dir, "list_chat.txt")
            chat_has_alpha = video_has_alpha(self.ffmpeg_bin, chat_vid) if do_chat else False
            chat_ext = ".mov" if chat_has_alpha else ".mkv"
            temp_concat_chat = os.path.join(job_dir, f"react_concat_chat{chat_ext}")

            clean_audio_wav = None
            cap = None

            try:
                os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
                os.makedirs(temp_dir, exist_ok=True)
                if do_chat: os.makedirs(temp_chat_dir, exist_ok=True)

                self.log("=" * 60)
                self.log(f"СТАРТ МОНТАЖА РЕАКЦИИ / КЕЙСОВ: {len(parsed_fragments)} фрагментов...")

                cap = cv2.VideoCapture(vid)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                total_sec = total_frames / fps
                _ff_dur = media_duration(vid, self.ffmpeg_bin)
                if _ff_dur and abs(_ff_dur - total_sec) > 1.0:
                    total_sec = _ff_dur
                src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
                src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

                normalized_fragments = []
                for s_val, e_val in parsed_fragments:
                    s_norm = max(0.0, min(total_sec, s_val))
                    e_norm = min(total_sec, e_val if e_val is not None else total_sec)
                    if e_norm > s_norm:
                        normalized_fragments.append((s_norm, e_norm))

                if not normalized_fragments:
                    cap.release()
                    raise RuntimeError("Время конца отрезков должно быть больше времени начала!")

                # Пересекающиеся фрагменты склеиваем, чтобы не было дублей в готовом видео
                normalized_fragments.sort(key=lambda x: x[0])
                merged_frags = []
                for s_f, e_f in normalized_fragments:
                    if merged_frags and s_f <= merged_frags[-1][1] + 0.5:
                        merged_frags[-1][1] = max(merged_frags[-1][1], e_f)
                    else:
                        merged_frags.append([s_f, e_f])
                normalized_fragments = [(s_f, e_f) for s_f, e_f in merged_frags]

                is_reaction = "Реакция" in mode_text
                if is_reaction:
                    self.log("[РЕЖИМ] Реакция: видео сохраняется целиком, без вырезания пауз и донатов.")

                all_final_segments = []

                for frag_idx, (seg_start, seg_end) in enumerate(normalized_fragments):
                    seg_duration = seg_end - seg_start
                    self.log(f"--- ОБРАБОТКА ФРАГМЕНТА #{frag_idx+1} ({int(seg_start//3600)}ч {int((seg_start%3600)//60):02d}м -> {int(seg_end//3600)}ч {int((seg_end%3600)//60):02d}м, длина: {int(seg_duration//60)} мин) ---")

                    if is_reaction:
                        all_final_segments.append([seg_start, seg_end])
                        self.log(f"[РЕАКЦИЯ] Фрагмент #{frag_idx+1} сохранён целиком.")
                        continue

                    sample_interval = 1.0
                    sample_times = np.arange(seg_start, seg_end, sample_interval)
                    motion_scores = np.zeros(len(sample_times))
                    prev_crop = None

                    for idx, t in enumerate(sample_times):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            self.log(f"[ВНИМАНИЕ] Не удалось прочитать кадр на {int(t)} с — остаток фрагмента оставляю без нарезки.")
                            motion_scores[idx:] = 999.0
                            break
                        h, w = frame.shape[:2]
                        crop = cv2.cvtColor(frame[int(h*0.15):int(h*0.85), int(w*0.15):int(w*0.85)], cv2.COLOR_BGR2GRAY)
                        crop_small = cv2.resize(crop, (160, 90))

                        if prev_crop is not None:
                            diff = cv2.absdiff(crop_small, prev_crop)
                            motion_scores[idx] = np.mean(diff)
                        prev_crop = crop_small
                        if idx and idx % 300 == 0:
                            self.log(f"[АНАЛИЗ] Фрагмент #{frag_idx+1}: {idx}/{len(sample_times)} с")

                    donation_ranges = []
                    if cut_donations and WHISPER_AVAILABLE:
                        self.log(f"Поиск донатов во фрагменте #{frag_idx+1}...")
                        temp_wav = os.path.join(TEMP_DIR, f"temp_react_whisper_{frag_idx}.wav")
                        subprocess.run([
                            self.ffmpeg_bin, "-y", "-ss", str(seg_start), "-to", str(seg_end),
                            "-i", vid, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", temp_wav
                        ], capture_output=True)

                        model = get_whisper_model()
                        segments, _ = model.transcribe(temp_wav, language="ru", word_timestamps=True, vad_filter=True, beam_size=1)

                        for seg in segments:
                            if not seg.words: continue
                            for w_item in seg.words:
                                clean_w = re.sub(r"[^\w]", "", w_item.word).lower()
                                if clean_w in DONATION_TRIGGERS:
                                    abs_st = seg_start + w_item.start - 2.0
                                    abs_en = seg_start + w_item.end + 8.0
                                    donation_ranges.append([max(seg_start, abs_st), min(seg_end, abs_en)])

                        if os.path.exists(temp_wav): os.remove(temp_wav)

                    donation_ranges.sort(key=lambda x: x[0])
                    merged_donations = []
                    for d_r in donation_ranges:
                        if not merged_donations: merged_donations.append(d_r)
                        elif d_r[0] <= merged_donations[-1][1] + 3.0:
                            merged_donations[-1][1] = max(merged_donations[-1][1], d_r[1])
                        else: merged_donations.append(d_r)

                    motion_threshold = 2.2

                    keep_segments = []
                    pause_start = None

                    for sec_idx, t in enumerate(sample_times):
                        is_playing = motion_scores[sec_idx] > motion_threshold
                        is_in_donation = any(d[0] <= t <= d[1] for d in merged_donations)

                        if is_playing:
                            if pause_start is not None:
                                pause_dur = t - pause_start
                                if pause_dur > max_pause_sec or is_in_donation:
                                    keep_segments.append([pause_start, pause_start + 4.5])
                                    keep_segments.append([max(pause_start + 4.5, t - 2.0), t])
                                else:
                                    keep_segments.append([pause_start, t])
                                pause_start = None
                            keep_segments.append([t, t + sample_interval])
                        else:
                            if pause_start is None:
                                pause_start = t

                    if pause_start is not None:
                        keep_segments.append([pause_start, min(seg_end, pause_start + 4.5)])

                    keep_segments.sort(key=lambda x: x[0])
                    frag_final = []
                    for seg in keep_segments:
                        if not frag_final: frag_final.append(seg)
                        elif seg[0] <= frag_final[-1][1] + 0.5:
                            frag_final[-1][1] = max(frag_final[-1][1], seg[1])
                        else: frag_final.append(seg)

                    all_final_segments.extend(frag_final)

                cap.release()

                self.log(f"[РЕЗУЛЬТАТ] Сформировано {len(all_final_segments)} непрерывных сцен.")

                clip_names = []
                chat_clip_names = []
                slice_args = [
                    "-vf", "setpts=PTS-STARTPTS", "-af", "asetpts=PTS-STARTPTS,aresample=44100:first_pts=0",
                ] + video_enc_args(self.ffmpeg_bin, "ultrafast", 22, 60) + [
                    "-c:a", "pcm_s16le", "-ar", "44100"
                ]

                for idx, (st, en) in enumerate(all_final_segments):
                    check_cancelled()
                    fn = f"react_{idx:04d}.mkv"
                    clip_path = os.path.join(temp_dir, fn)
                    cmd = [self.ffmpeg_bin, "-y", "-ss", str(st), "-to", str(en), "-i", vid] + slice_args + [clip_path]
                    res = ffmpeg_run(cmd, self.ffmpeg_bin, self.log)
                    if res.returncode != 0 or not os.path.exists(clip_path) or os.path.getsize(clip_path) < 1024:
                        raise RuntimeError(f"Не удалось нарезать сцену #{idx+1} ({st:.1f}–{en:.1f} с): {res.stderr.strip()[-300:]}")
                    clip_names.append(fn)

                    if do_chat:
                        cfn = f"chat_{idx:04d}{chat_ext}"
                        chat_path = os.path.join(temp_chat_dir, cfn)
                        if chat_has_alpha:
                            cmd_c = [self.ffmpeg_bin, "-y", "-ss", str(st), "-to", str(en), "-i", chat_vid,
                                     "-vf", "format=rgba,setpts=PTS-STARTPTS",
                                     "-c:v", "qtrle", "-pix_fmt", "rgba", "-r", "30",
                                     "-an", chat_path]
                        else:
                            cmd_c = [self.ffmpeg_bin, "-y", "-ss", str(st), "-to", str(en), "-i", chat_vid,
                                     "-vf", "setpts=PTS-STARTPTS"] + video_enc_args(self.ffmpeg_bin, "ultrafast", 22, 60) + [
                                     "-an", chat_path]
                        res = ffmpeg_run(cmd_c, self.ffmpeg_bin, self.log)
                        if res.returncode != 0 or not os.path.exists(chat_path) or os.path.getsize(chat_path) < 1024:
                            self.log("[ЧАТ] Не удалось нарезать чат — накладывать не буду.")
                            do_chat = False
                        else:
                            chat_clip_names.append(cfn)

                _write_concat_list(temp_list, clip_names)

                res = _run_tracked([self.ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", os.path.abspath(temp_concat)],
                                   cwd=temp_dir)
                if res.returncode != 0 or not os.path.exists(temp_concat) or os.path.getsize(temp_concat) < 1024:
                    raise RuntimeError(f"Не удалось склеить сцены: {res.stderr.strip()[-300:]}")

                if do_chat:
                    _write_concat_list(temp_chat_list, chat_clip_names)
                    res = _run_tracked([self.ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", "list_chat.txt", "-c", "copy", os.path.abspath(temp_concat_chat)],
                                       cwd=temp_chat_dir)
                    if res.returncode != 0 or not os.path.exists(temp_concat_chat) or os.path.getsize(temp_concat_chat) < 1024:
                        self.log("[ЧАТ] Не удалось склеить чат — накладывать не буду.")
                        do_chat = False

                if do_react_censor:
                    clean_audio_wav, _ = self.mute_audio_data(temp_concat, sw_file)

                inputs = ["-i", temp_concat]
                filter_chains = []
                cur_v = "0:v"

                if do_overlay:
                    bx, by, bw, bh = r_banner_box
                    real_png = remove_fake_checkerboard_transparency(png_file, self.log)
                    if not real_png or not os.path.exists(real_png):
                        self.log("[ОВЕРЛЕЙ] PNG не найден — пропускаю наложение.")
                        do_overlay = False
                    else:
                        logo_idx = len(inputs) // 2
                        inputs.extend(["-i", real_png])

                        target_w = int(bw * 1.5); target_h = int(bh * 1.5)
                        cx_pt = bx + bw // 2; cy_pt = by + bh // 2
                        pos_x = max(0, min(src_w - target_w, cx_pt - target_w // 2))
                        pos_y = max(0, min(src_h - target_h, cy_pt - target_h // 2))

                        filter_chains.append(f"[{logo_idx}:v]scale={target_w}:{target_h}[logo]")
                        filter_chains.append(f"[{cur_v}][logo]overlay={pos_x}:{pos_y}[v_out]")
                        cur_v = "v_out"

                if do_chat and os.path.exists(temp_concat_chat):
                    chat_idx = len(inputs) // 2
                    inputs.extend(["-i", temp_concat_chat])
                    cx, cy, cw, ch_h = r_chat_box
                    filter_chains.append(f"[{chat_idx}:v]scale={cw}:{ch_h}[chat_scaled]")
                    filter_chains.append(f"[{cur_v}][chat_scaled]overlay={cx}:{cy}[v_chat]")
                    cur_v = "v_chat"

                enc = video_enc_args(self.ffmpeg_bin, "faster", 20, 60) + ["-c:a", "aac", "-b:a", "192k"]
                expected_duration = sum(en - st for st, en in all_final_segments)
                if filter_chains:
                    audio_src = f"{len(inputs)//2}:a:0" if clean_audio_wav else "0:a:0"
                    if clean_audio_wav: inputs.extend(["-i", clean_audio_wav])
                    cmd_final = [self.ffmpeg_bin, "-y"] + inputs + ["-filter_complex", ";".join(filter_chains), "-map", f"[{cur_v}]", "-map", audio_src] + enc + [out]
                else:
                    cmd_final = [self.ffmpeg_bin, "-y", "-i", temp_concat]
                    if clean_audio_wav:
                        cmd_final.extend(["-i", clean_audio_wav, "-map", "0:v:0", "-map", "1:a:0"] + enc + [out])
                    else:
                        # Видео копируем без перекодирования, но звук обязательно в AAC:
                        # MP4 с PCM-звуком читается не всеми плеерами и хуже грузится на площадки.
                        cmd_final.extend(["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out])

                res = ffmpeg_run(cmd_final, self.ffmpeg_bin, self.log)
                if res.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) < 1024:
                    raise RuntimeError(f"Финальный рендер не удался: {res.stderr.strip()[-500:]}")

                actual_duration = media_duration(out, self.ffmpeg_bin)
                if actual_duration is None:
                    self.log("[ПРОВЕРКА] Не удалось прочитать длительность готового файла.")
                else:
                    diff = actual_duration - expected_duration
                    self.log(f"[ПРОВЕРКА] Ожидалось {expected_duration:.1f} с, получилось {actual_duration:.1f} с (разница {diff:+.1f} с).")
                    if abs(diff) > 2.0:
                        self.log("[ВНИМАНИЕ] Длительность отличается больше чем на 2 секунды — проверьте файл.")

                self.log(f"[УСПЕХ] Готово! Сохранено в: {out}")
                self.root.after(0, lambda: messagebox.showinfo("Готово!", f"Все фрагменты смонтированы и склеены!\nФайл: {os.path.basename(out)}"))
            except CancelledError:
                self.log("[РЕАКЦИИ] Остановлено пользователем.")
            except Exception as e:
                self.log(f"[ОШИБКА] {e}")
                self.root.after(0, lambda msg=str(e): messagebox.showerror("Ошибка", msg))
            finally:
                if cap is not None:
                    try: cap.release()
                    except Exception: pass
                if clean_audio_wav and os.path.exists(clean_audio_wav):
                    try: os.remove(clean_audio_wav)
                    except Exception: pass
                shutil.rmtree(job_dir, ignore_errors=True)
                self.root.after(0, self.set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    # ---------------- ВКЛАДКА 3: ТОП КЛИПЫ ----------------
    def build_clips_tab(self):
        c_set_box = ttk.LabelFrame(self.tab_clips, text=" 1. Настройки поиска клипов ", padding="8"); c_set_box.pack(fill=tk.X, pady=4)
        row1 = ttk.Frame(c_set_box); row1.pack(fill=tk.X, pady=3)
        ttk.Label(row1, text="Канал стримера:").pack(side=tk.LEFT)
        self.clips_channel_entry = ttk.Entry(row1, width=15); self.clips_channel_entry.insert(0, "daxak"); self.clips_channel_entry.pack(side=tk.LEFT, padx=(5, 20))
        self.clips_period_combo = ttk.Combobox(row1, values=["За месяц (30 дней)", "За неделю (7 дней)", "За все время"], state="readonly", width=22)
        self.clips_period_combo.set("За месяц (30 дней)"); self.clips_period_combo.pack(side=tk.LEFT, padx=(5, 20))
        self.clips_count_spin = ttk.Spinbox(row1, from_=3, to=40, width=5); self.clips_count_spin.set(15); self.clips_count_spin.pack(side=tk.LEFT, padx=5)

        row2 = ttk.Frame(c_set_box); row2.pack(fill=tk.X, pady=3)
        ttk.Label(row2, text="Сохранить ролик как:").pack(side=tk.LEFT)
        self.clips_out_entry = ttk.Entry(row2, width=45); self.clips_out_entry.insert(0, os.path.abspath("DAXAK_TOP_CLIPS_MONTH.mp4")); self.clips_out_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(row2, text="Обзор...", command=self.browse_clips_out).pack(side=tk.LEFT)

        c_opt_box = ttk.LabelFrame(self.tab_clips, text=" 2. Стиль, плашки и оформление клипов ", padding="8"); c_opt_box.pack(fill=tk.X, pady=4)
        opt_t = ttk.Frame(c_opt_box); opt_t.pack(fill=tk.X, pady=2)
        self.clips_titles_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt_t, text="🏷 Анимированное название клипа", variable=self.clips_titles_var).pack(side=tk.LEFT)
        ttk.Label(opt_t, text="Анимация:").pack(side=tk.LEFT, padx=(16, 4))
        self.clips_title_anim_combo = ttk.Combobox(opt_t, values=CLIP_TITLE_ANIMS, state="readonly", width=26)
        self.clips_title_anim_combo.set(CLIP_TITLE_ANIMS[0])
        self.clips_title_anim_combo.pack(side=tk.LEFT)
        self.clips_fade_var = tk.BooleanVar(value=True); ttk.Checkbutton(c_opt_box, text="✨ Плавный переход между клипами (Smooth Fade)", variable=self.clips_fade_var).pack(anchor=tk.W)

        opt_r1 = ttk.Frame(c_opt_box); opt_r1.pack(fill=tk.X, pady=4)
        self.clips_censor_var = tk.BooleanVar(value=True); ttk.Checkbutton(opt_r1, text="🔇 Заглушать маты (Whisper)", variable=self.clips_censor_var).pack(side=tk.LEFT)
        self.clips_swears_entry = ttk.Entry(opt_r1, width=38); self.clips_swears_entry.pack(side=tk.LEFT, padx=8)
        ttk.Button(opt_r1, text="Обзор словаря...", command=self.browse_swears_file).pack(side=tk.LEFT)

        opt_r2 = ttk.Frame(c_opt_box); opt_r2.pack(fill=tk.X, pady=2)
        self.clips_overlay_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt_r2, text="💧 Размывать логотип FONBET", variable=self.clips_overlay_var).pack(side=tk.LEFT, padx=(0, 12))
        self.clips_blur_manual_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt_r2, text="Вручную (выделенная область)", variable=self.clips_blur_manual_var).pack(side=tk.LEFT)

        opt_r3 = ttk.Frame(c_opt_box); opt_r3.pack(fill=tk.X, pady=2)
        ttk.Button(opt_r3, text="🔍 Выделить 1-ю...", command=lambda: self.open_clips_blur_selector(1)).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(opt_r3, text="X:").pack(side=tk.LEFT); self.clips_blur_x_entry = ttk.Entry(opt_r3, width=5); self.clips_blur_x_entry.insert(0, "1520"); self.clips_blur_x_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(opt_r3, text="Y:").pack(side=tk.LEFT); self.clips_blur_y_entry = ttk.Entry(opt_r3, width=5); self.clips_blur_y_entry.insert(0, "25"); self.clips_blur_y_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(opt_r3, text="W:").pack(side=tk.LEFT); self.clips_blur_w_entry = ttk.Entry(opt_r3, width=5); self.clips_blur_w_entry.insert(0, "360"); self.clips_blur_w_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(opt_r3, text="H:").pack(side=tk.LEFT); self.clips_blur_h_entry = ttk.Entry(opt_r3, width=5); self.clips_blur_h_entry.insert(0, "95"); self.clips_blur_h_entry.pack(side=tk.LEFT, padx=(2, 8))
        self.clips_blur_ref_w, self.clips_blur_ref_h = 1920, 1080
        ttk.Label(opt_r3, text="(если выкл. «Вручную» — автопоиск)", font=("Arial", 8, "italic"), foreground="#00aa00").pack(side=tk.LEFT)

        opt_r4 = ttk.Frame(c_opt_box); opt_r4.pack(fill=tk.X, pady=2)
        self.clips_blur2_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt_r4, text="2-я зона:", variable=self.clips_blur2_var).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(opt_r4, text="🔍 Выделить 2-ю...", command=lambda: self.open_clips_blur_selector(2)).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(opt_r4, text="X:").pack(side=tk.LEFT); self.clips_blur2_x_entry = ttk.Entry(opt_r4, width=5); self.clips_blur2_x_entry.insert(0, "40"); self.clips_blur2_x_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(opt_r4, text="Y:").pack(side=tk.LEFT); self.clips_blur2_y_entry = ttk.Entry(opt_r4, width=5); self.clips_blur2_y_entry.insert(0, "940"); self.clips_blur2_y_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(opt_r4, text="W:").pack(side=tk.LEFT); self.clips_blur2_w_entry = ttk.Entry(opt_r4, width=5); self.clips_blur2_w_entry.insert(0, "320"); self.clips_blur2_w_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(opt_r4, text="H:").pack(side=tk.LEFT); self.clips_blur2_h_entry = ttk.Entry(opt_r4, width=5); self.clips_blur2_h_entry.insert(0, "90"); self.clips_blur2_h_entry.pack(side=tk.LEFT, padx=(2, 8))

        self.btn_run_clips = ttk.Button(self.tab_clips, text="🔥 СКАЧАТЬ КЛИПЫ И СОБРАТЬ ЛУЧШИЕ МОМЕНТЫ", command=self.start_clips_pipeline)
        self.btn_run_clips.pack(fill=tk.X, pady=10, ipady=6)

    def browse_clips_out(self):
        fn = filedialog.asksaveasfilename(title="Сохранить клипы", defaultextension=".mp4", filetypes=[("MP4 Video", "*.mp4")])
        if fn:
            self.clips_out_entry.delete(0, tk.END); self.clips_out_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def open_clips_blur_selector(self, slot=1):
        video_p = filedialog.askopenfilename(
            title=f"Выберите любой клип или VOD для выделения зоны размытия #{slot}",
            filetypes=[("Видео", "*.mp4 *.mkv *.mov *.avi *.ts"), ("Все", "*.*")]
        )
        if not video_p or not os.path.exists(video_p):
            return
        overlays = []
        for s_idx, entries, col in (
            (1, (self.clips_blur_x_entry, self.clips_blur_y_entry, self.clips_blur_w_entry, self.clips_blur_h_entry), "#ffdd00"),
            (2, (self.clips_blur2_x_entry, self.clips_blur2_y_entry, self.clips_blur2_w_entry, self.clips_blur2_h_entry), "#00ccff"),
        ):
            try:
                cx, cy, cw, ch = (int(e.get()) for e in entries)
                overlays.append((cx, cy, cw, ch, col, f"ZONE {s_idx}"))
            except Exception:
                pass
        def _on_pick(ux, uy, uw, uh, fw, fh):
            if uw > 15 and uh > 10:
                target_entries = (
                    (self.clips_blur2_x_entry, self.clips_blur2_y_entry, self.clips_blur2_w_entry, self.clips_blur2_h_entry)
                    if slot == 2 else
                    (self.clips_blur_x_entry, self.clips_blur_y_entry, self.clips_blur_w_entry, self.clips_blur_h_entry)
                )
                for e, v in zip(target_entries, (ux, uy, uw, uh)):
                    e.delete(0, tk.END); e.insert(0, str(v))
                self.clips_blur_ref_w, self.clips_blur_ref_h = fw, fh
                self.clips_overlay_var.set(True)
                if slot == 2:
                    self.clips_blur2_var.set(True)
                else:
                    self.clips_blur_manual_var.set(True)
                self.save_settings()
                self.log(f"[КЛИПЫ] Зона размытия #{slot} сохранена: X={ux}, Y={uy}, {uw}x{uh} (кадр {fw}x{fh})")
        self.open_tk_roi_selector(video_p, f"Зона размытия #{slot} (Клипы)", on_select=_on_pick, overlays=overlays)

    def start_clips_pipeline(self):
        self.save_settings()
        ch = self.clips_channel_entry.get().strip() or "daxak"
        out = self.clips_out_entry.get().strip()
        period = self.clips_period_combo.get()
        range_code = "7d" if "недел" in period else ("all" if "все время" in period else "30d")
        limit = int(self.clips_count_spin.get())
        if not out: messagebox.showerror("Ошибка", "Укажите имя для сохранения!"); return

        do_titles = self.clips_titles_var.get()
        title_anim = self.clips_title_anim_combo.get() if hasattr(self, "clips_title_anim_combo") else CLIP_TITLE_ANIMS[0]
        do_fade = self.clips_fade_var.get()
        do_censor = self.clips_censor_var.get()
        sw_file = self.clips_swears_entry.get().strip()
        do_overlay = self.clips_overlay_var.get()
        manual_boxes = []
        extra_boxes = []
        manual_ref = (getattr(self, "clips_blur_ref_w", 1920), getattr(self, "clips_blur_ref_h", 1080))
        if do_overlay and getattr(self, "clips_blur_manual_var", None) and self.clips_blur_manual_var.get():
            try:
                manual_boxes.append((
                    int(self.clips_blur_x_entry.get()),
                    int(self.clips_blur_y_entry.get()),
                    int(self.clips_blur_w_entry.get()),
                    int(self.clips_blur_h_entry.get()),
                ))
            except Exception:
                messagebox.showerror("Ошибка", "Координаты 1-й зоны размытия должны быть числами!"); return
        if do_overlay and getattr(self, "clips_blur2_var", None) and self.clips_blur2_var.get():
            try:
                b2 = (
                    int(self.clips_blur2_x_entry.get()),
                    int(self.clips_blur2_y_entry.get()),
                    int(self.clips_blur2_w_entry.get()),
                    int(self.clips_blur2_h_entry.get()),
                )
                if manual_boxes:
                    manual_boxes.append(b2)
                else:
                    extra_boxes.append(b2)
            except Exception:
                messagebox.showerror("Ошибка", "Координаты 2-й зоны размытия должны быть числами!"); return

        if do_censor and WHISPER_AVAILABLE and (not sw_file or not os.path.exists(sw_file)):
            messagebox.showerror("Ошибка", "Словарь матов не найден!"); return

        out_dir = os.path.dirname(os.path.abspath(out))
        if out_dir: os.makedirs(out_dir, exist_ok=True)

        self.set_busy(True)
        def worker():
            temp_dir = os.path.join(TEMP_DIR, "dota_studio_clips")
            try:
                clip_items = download_top_twitch_clips_ytdlp(ch, range_code, limit, temp_dir, self.log)
                if not clip_items: raise RuntimeError("Не удалось скачать клипы.")

                self.log(f"[КЛИПЫ] Скачано {len(clip_items)}. Накладываю титры и собираю сборник...")
                build_clips_compilation(clip_items, out, self.ffmpeg_bin,
                                        titles=do_titles, fade=do_fade,
                                        blur_banner=do_overlay,
                                        log=self.log, title_anim=title_anim,
                                        manual_boxes=manual_boxes or None,
                                        extra_boxes=extra_boxes or None,
                                        manual_ref=manual_ref)

                if do_censor and WHISPER_AVAILABLE:
                    self.log("[КЛИПЫ] Заглушка матов...")
                    clean_wav, muted = self.mute_audio_data(out, sw_file)
                    if clean_wav and os.path.exists(clean_wav):
                        tmp_out = out + ".muted.mp4"
                        r = subprocess.run([self.ffmpeg_bin, "-y", "-i", out, "-i", clean_wav,
                                            "-map", "0:v:0", "-map", "1:a:0",
                                            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                                            "-shortest", tmp_out], capture_output=True, text=True, errors="replace")
                        if r.returncode == 0:
                            os.replace(tmp_out, out)
                        try: os.remove(clean_wav)
                        except Exception: pass
                        self.log(f"[КЛИПЫ] Заглушено матов: {muted}")

                self.log(f"[УСПЕХ] Сборник готов: {out}")
                self.root.after(0, lambda: messagebox.showinfo("Готово!", "Клипы собраны!"))
            except Exception as e:
                self.log(f"[ОШИБКА] {e}")
            finally:
                if os.path.exists(temp_dir): shutil.rmtree(temp_dir, ignore_errors=True)
                self.root.after(0, self.set_busy, False)
        threading.Thread(target=worker, daemon=True).start()

    # ---------------- ВКЛАДКА 4: SHORTS (9:16) ----------------
    def build_shorts_tab(self):
        s_box = ttk.LabelFrame(self.tab_shorts, text=" 1. Выбор видео ", padding="8"); s_box.pack(fill=tk.X, pady=4)
        ttk.Label(s_box, text="Исходное видео:").grid(row=0, column=0, sticky=tk.W)
        self.shorts_input_entry = ttk.Entry(s_box, width=58); self.shorts_input_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(s_box, text="Обзор...", command=self.browse_shorts_input).grid(row=0, column=2)
        ttk.Label(s_box, text="Папка для Shorts:").grid(row=1, column=0, sticky=tk.W)
        self.shorts_out_dir_entry = ttk.Entry(s_box, width=58); self.shorts_out_dir_entry.insert(0, os.path.abspath("Shorts_Result")); self.shorts_out_dir_entry.grid(row=1, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(s_box, text="Выбрать...", command=self.browse_shorts_out_dir).grid(row=1, column=2)
        s_box.columnconfigure(1, weight=1)

        cam_box = ttk.LabelFrame(self.tab_shorts, text=" 2. Позиция вебки (сверху 1080x600; при 2 вебках — рядом по 540x600) ", padding="8"); cam_box.pack(fill=tk.X, pady=4)
        c_row1 = ttk.Frame(cam_box); c_row1.pack(fill=tk.X, pady=3)
        ttk.Button(c_row1, text="🔍 Вебка 1 (мышкой)", command=lambda: self.open_shorts_cam_selector(1)).pack(side=tk.LEFT, padx=(0, 15))
        ttk.Label(c_row1, text="X:").pack(side=tk.LEFT); self.shorts_cam_x = ttk.Entry(c_row1, width=5); self.shorts_cam_x.insert(0, "1520"); self.shorts_cam_x.pack(side=tk.LEFT, padx=2)
        ttk.Label(c_row1, text="Y:").pack(side=tk.LEFT); self.shorts_cam_y = ttk.Entry(c_row1, width=5); self.shorts_cam_y.insert(0, "720"); self.shorts_cam_y.pack(side=tk.LEFT, padx=2)
        ttk.Label(c_row1, text="W:").pack(side=tk.LEFT); self.shorts_cam_w = ttk.Entry(c_row1, width=5); self.shorts_cam_w.insert(0, "400"); self.shorts_cam_w.pack(side=tk.LEFT, padx=2)
        ttk.Label(c_row1, text="H:").pack(side=tk.LEFT); self.shorts_cam_h = ttk.Entry(c_row1, width=5); self.shorts_cam_h.insert(0, "300"); self.shorts_cam_h.pack(side=tk.LEFT, padx=2)

        c_row2 = ttk.Frame(cam_box); c_row2.pack(fill=tk.X, pady=3)
        self.shorts_cam2_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(c_row2, text="📷 Вторая вебка", variable=self.shorts_cam2_var).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(c_row2, text="🔍 Вебка 2 (мышкой)", command=lambda: self.open_shorts_cam_selector(2)).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(c_row2, text="X:").pack(side=tk.LEFT); self.shorts_cam2_x = ttk.Entry(c_row2, width=5); self.shorts_cam2_x.insert(0, "0"); self.shorts_cam2_x.pack(side=tk.LEFT, padx=2)
        ttk.Label(c_row2, text="Y:").pack(side=tk.LEFT); self.shorts_cam2_y = ttk.Entry(c_row2, width=5); self.shorts_cam2_y.insert(0, "720"); self.shorts_cam2_y.pack(side=tk.LEFT, padx=2)
        ttk.Label(c_row2, text="W:").pack(side=tk.LEFT); self.shorts_cam2_w = ttk.Entry(c_row2, width=5); self.shorts_cam2_w.insert(0, "400"); self.shorts_cam2_w.pack(side=tk.LEFT, padx=2)
        ttk.Label(c_row2, text="H:").pack(side=tk.LEFT); self.shorts_cam2_h = ttk.Entry(c_row2, width=5); self.shorts_cam2_h.insert(0, "300"); self.shorts_cam2_h.pack(side=tk.LEFT, padx=2)

        param_box = ttk.LabelFrame(self.tab_shorts, text=" 3. Настройки нарезки ", padding="8"); param_box.pack(fill=tk.X, pady=4)
        self.shorts_count_spin = ttk.Spinbox(param_box, from_=1, to=15, width=5); self.shorts_count_spin.set(5); self.shorts_count_spin.pack(side=tk.LEFT, padx=5)
        self.shorts_dur_lbl = ttk.Label(param_box, text="Длина: 30 сек", font=("Arial", 9, "bold")); self.shorts_dur_lbl.pack(side=tk.LEFT, padx=10)
        self.shorts_dur_slider = ttk.Scale(param_box, from_=15, to=55, orient=tk.HORIZONTAL, command=self.on_shorts_slider); self.shorts_dur_slider.set(30); self.shorts_dur_slider.pack(fill=tk.X, pady=3)

        p_row2 = ttk.Frame(param_box); p_row2.pack(fill=tk.X, pady=3)
        self.shorts_censor_var = tk.BooleanVar(value=True); ttk.Checkbutton(p_row2, text="🔇 Заглушать маты", variable=self.shorts_censor_var).pack(side=tk.LEFT)
        self.shorts_swears_entry = ttk.Entry(p_row2, width=38); self.shorts_swears_entry.pack(side=tk.LEFT, padx=8)
        ttk.Button(p_row2, text="Обзор словаря...", command=self.browse_swears_file).pack(side=tk.LEFT)

        p_row3 = ttk.Frame(param_box); p_row3.pack(fill=tk.X, pady=3)
        self.shorts_smart_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(p_row3, text="🤖 Выбирать моменты через DeepSeek (берёт втрое больше кандидатов и оценивает по расшифровке)",
                        variable=self.shorts_smart_var).pack(anchor=tk.W)
        ttk.Label(param_box, text="Без галочки берутся самые громкие места — на IRL это часто крик и толпа.",
                  font=("Arial", 8, "italic"), foreground="#00aa00").pack(anchor=tk.W)

        ad_box = ttk.LabelFrame(self.tab_shorts, text=" 4. Реклама DotaUp (вставка в начало) ", padding="8"); ad_box.pack(fill=tk.X, pady=4)
        self.shorts_ad_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ad_box, text="Вставлять рекламный ролик в начало каждого Shorts", variable=self.shorts_ad_var).pack(anchor=tk.W)
        ad_row = ttk.Frame(ad_box); ad_row.pack(fill=tk.X, pady=3)
        ttk.Label(ad_row, text="Ролик:").pack(side=tk.LEFT)
        self.shorts_ad_entry = ttk.Entry(ad_row, width=48); self.shorts_ad_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Button(ad_row, text="Обзор...", command=self.browse_shorts_ad).pack(side=tk.LEFT)
        ttk.Label(ad_box, text="Ролик играет целиком и без изменений: шортс замирает, звук молчит, потом продолжается.", font=("Arial", 8, "italic"), foreground="#00aa00").pack(anchor=tk.W)

        self.btn_run_shorts = ttk.Button(self.tab_shorts, text="📱 НАРЕЗАТЬ ВЕРТИКАЛЬНЫЕ SHORTS (9:16)", command=self.start_shorts_pipeline)
        self.btn_run_shorts.pack(fill=tk.X, pady=10, ipady=6)

    def browse_shorts_input(self):
        fn = filedialog.askopenfilename(title="Выберите видео для Shorts", filetypes=[("Видео", "*.mp4 *.mkv *.avi *.mov"), ("Все", "*.*")])
        if fn:
            self.shorts_input_entry.delete(0, tk.END); self.shorts_input_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_shorts_out_dir(self):
        dn = filedialog.askdirectory(title="Выберите папку для Shorts")
        if dn:
            self.shorts_out_dir_entry.delete(0, tk.END); self.shorts_out_dir_entry.insert(0, os.path.normpath(dn))
            self.save_settings()

    def browse_shorts_ad(self):
        fn = filedialog.askopenfilename(title="Выберите рекламный ролик DotaUp", filetypes=[("Видео", "*.mp4 *.mov *.mkv *.webm"), ("Все", "*.*")])
        if fn:
            self.shorts_ad_entry.delete(0, tk.END); self.shorts_ad_entry.insert(0, os.path.normpath(fn))
            self.shorts_ad_var.set(True)
            self.save_settings()

    def open_shorts_cam_selector(self, slot=1):
        video_p = self.shorts_input_entry.get().strip() or self.cut_input_entry.get().strip()
        if not video_p or not os.path.exists(video_p): messagebox.showerror("Ошибка", "Сначала выберите видео!"); return
        overlays = []
        try:
            c1x, c1y = int(self.shorts_cam_x.get()), int(self.shorts_cam_y.get())
            c1w, c1h = int(self.shorts_cam_w.get()), int(self.shorts_cam_h.get())
            if c1w > 10 and c1h > 10:
                overlays.append((c1x, c1y, c1w, c1h, "#00dd44", "CAM 1"))
        except Exception:
            pass
        if getattr(self, "shorts_cam2_var", None) and self.shorts_cam2_var.get():
            try:
                c2x, c2y = int(self.shorts_cam2_x.get()), int(self.shorts_cam2_y.get())
                c2w, c2h = int(self.shorts_cam2_w.get()), int(self.shorts_cam2_h.get())
                if c2w > 10 and c2h > 10:
                    overlays.append((c2x, c2y, c2w, c2h, "#00ccff", "CAM 2"))
            except Exception:
                pass

        def _on_pick(ux, uy, uw, uh, _fw, _fh):
            if uw > 30 and uh > 30:
                if slot == 2:
                    self.shorts_cam2_x.delete(0, tk.END); self.shorts_cam2_x.insert(0, str(ux))
                    self.shorts_cam2_y.delete(0, tk.END); self.shorts_cam2_y.insert(0, str(uy))
                    self.shorts_cam2_w.delete(0, tk.END); self.shorts_cam2_w.insert(0, str(uw))
                    self.shorts_cam2_h.delete(0, tk.END); self.shorts_cam2_h.insert(0, str(uh))
                    self.shorts_cam2_var.set(True)
                else:
                    self.shorts_cam_x.delete(0, tk.END); self.shorts_cam_x.insert(0, str(ux))
                    self.shorts_cam_y.delete(0, tk.END); self.shorts_cam_y.insert(0, str(uy))
                    self.shorts_cam_w.delete(0, tk.END); self.shorts_cam_w.insert(0, str(uw))
                    self.shorts_cam_h.delete(0, tk.END); self.shorts_cam_h.insert(0, str(uh))
                self.save_settings()
                self.log(f"[SHORTS] Вебка {slot} зафиксирована: X={ux}, Y={uy}, {uw}x{uh} px")
        self.open_tk_roi_selector(video_p, f"Выделите ВЕБКУ {slot} (Shorts)", on_select=_on_pick, overlays=overlays)

    def start_shorts_pipeline(self):
        vid = self.shorts_input_entry.get().strip(); out_dir = self.shorts_out_dir_entry.get().strip()
        if not vid or not os.path.exists(vid): messagebox.showerror("Ошибка", "Выберите видео!"); return
        ad_file = self.shorts_ad_entry.get().strip() if self.shorts_ad_var.get() else ""
        if ad_file and not os.path.exists(ad_file): messagebox.showerror("Ошибка", "Файл рекламы не найден!"); return
        use_cam2 = getattr(self, "shorts_cam2_var", None) is not None and self.shorts_cam2_var.get()
        try:
            cam_x, cam_y = int(self.shorts_cam_x.get()), int(self.shorts_cam_y.get())
            cam_w, cam_h = int(self.shorts_cam_w.get()), int(self.shorts_cam_h.get())
            if use_cam2:
                cam2_x, cam2_y = int(self.shorts_cam2_x.get()), int(self.shorts_cam2_y.get())
                cam2_w, cam2_h = int(self.shorts_cam2_w.get()), int(self.shorts_cam2_h.get())
            else:
                cam2_x = cam2_y = cam2_w = cam2_h = 0
        except Exception: messagebox.showerror("Ошибка", "Координаты должны быть числами!"); return

        count = int(self.shorts_count_spin.get()); short_dur = int(self.shorts_dur_slider.get())
        # Снимок всех Tk-настроек строго на главном потоке
        smart_on = getattr(self, "shorts_smart_var", None) is not None and self.shorts_smart_var.get()
        smart_key = ((self.deepseek_key_entry.get().strip() if hasattr(self, "deepseek_key_entry") else "")
                     or os.environ.get("DEEPSEEK_API_KEY", "").strip())
        do_shorts_censor_req = self.shorts_censor_var.get() and WHISPER_AVAILABLE
        shorts_sw_file = self.shorts_swears_entry.get().strip()
        self.set_busy(True)

        def worker():
            job_dir = tempfile.mkdtemp(prefix="d2s_shorts_", dir=TEMP_DIR)
            temp_audio = os.path.join(job_dir, "shorts_audio.wav")
            try:
                self.set_progress(5.0, "Shorts: анализ аудио...")
                _run_tracked([self.ffmpeg_bin, "-y", "-i", vid, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", temp_audio])
                rate, raw_pcm = wavfile.read(temp_audio)
                data = raw_pcm.astype(np.float32)
                window_size = 16000; num_windows = len(data) // window_size
                if num_windows > 0:
                    rms_values = np.sqrt(np.mean(data[:num_windows * window_size].reshape(num_windows, window_size) ** 2, axis=1))
                else:
                    rms_values = np.zeros(0, dtype=np.float32)

                pks, _ = find_peaks(rms_values, distance=short_dur + 5)
                pool = sorted(pks, key=lambda p: rms_values[p], reverse=True)[:max(count * 3, count)]
                if smart_on and smart_key and WHISPER_AVAILABLE:
                    self.set_progress(15.0, "Shorts: оценка кандидатов DeepSeek...")
                    self.log(f"[SHORTS] Оцениваю {len(pool)} кандидатов через DeepSeek...")
                    chosen_peaks = deepseek_pick_shorts(pool, vid, short_dur, smart_key, count, self.log)
                    if not chosen_peaks:
                        chosen_peaks = sorted(pool[:count])
                else:
                    chosen_peaks = sorted(pool[:count])
                self.log(f"[SHORTS] Отобрано моментов: {len(chosen_peaks)}")

                os.makedirs(out_dir, exist_ok=True)
                if use_cam2 and cam2_w > 10 and cam2_h > 10:
                    stack = (
                        f"[0:v]crop={cam_w}:{cam_h}:{cam_x}:{cam_y},scale=540:600:force_original_aspect_ratio=increase,crop=540:600[cam1];"
                        f"[0:v]crop={cam2_w}:{cam2_h}:{cam2_x}:{cam2_y},scale=540:600:force_original_aspect_ratio=increase,crop=540:600[cam2];"
                        f"[cam1][cam2]hstack[cam];"
                        f"[0:v]crop=1300:1080:310:0,scale=1080:1320:force_original_aspect_ratio=increase,crop=1080:1320[game];"
                        f"[cam][game]vstack"
                    )
                else:
                    stack = (
                        f"[0:v]crop={cam_w}:{cam_h}:{cam_x}:{cam_y},scale=1080:600:force_original_aspect_ratio=increase,crop=1080:600[cam];"
                        f"[0:v]crop=1300:1080:310:0,scale=1080:1320:force_original_aspect_ratio=increase,crop=1080:1320[game];"
                        f"[cam][game]vstack"
                    )
                chroma = False
                if ad_file:
                    ad_cov, ad_green, ad_dur = ad_probe(self.ffmpeg_bin, ad_file)
                    chroma = ad_dur is not None and ad_green is not None and ad_green > 40.0
                    if chroma:
                        self.log("[РЕКЛАМА] Хромакей: зелёный фон вырезается, ролик ложится поверх шорта.")
                    elif ad_cov is not None and ad_cov < 30.0:
                        self.log(f"[РЕКЛАМА] ВНИМАНИЕ: ролик займёт {ad_cov:.0f}% кадра, DotaUp платит только от 30%")
                    elif ad_cov:
                        self.log(f"[РЕКЛАМА] Ролик займёт {ad_cov:.0f}% кадра, вставка перед пиком.")

                do_shorts_censor = do_shorts_censor_req
                if do_shorts_censor and (not shorts_sw_file or not os.path.exists(shorts_sw_file)):
                    self.log("[SHORTS] Словарь матов не найден — цензура пропущена.")
                    do_shorts_censor = False

                n_sh = max(1, len(chosen_peaks))
                for idx, p in enumerate(chosen_peaks):
                    check_cancelled()
                    self.set_progress(20.0 + 75.0 * (idx / n_sh), f"Shorts: рендер {idx+1}/{n_sh}...")
                    start_s = max(0, p - int(short_dur * 0.35)); end_s = start_s + short_dur
                    out_name = os.path.join(out_dir, f"short_{idx+1:02d}.mp4")
                    if chroma:
                        # шортс замирает на время ролика, поэтому пик окажется через 0.5 с после его конца
                        ad_at = max(0.5, (p - start_s) - 0.5)
                        filter_complex = shorts_ad_overlay_filter(stack, ad_at, ad_dur)
                        self.log(f"[РЕКЛАМА] {os.path.basename(out_name)}: ролик на {int(ad_at//60)}:{int(ad_at%60):02d}, шортс на паузе, пик после.")
                    elif ad_file:
                        ad_at = max(1.0, (p - start_s) - 1.0)
                        filter_complex = shorts_ad_splice_filter(stack, ad_at)
                        self.log(f"[РЕКЛАМА] {os.path.basename(out_name)}: ролик на {int(ad_at//60)}:{int(ad_at%60):02d}, пик сразу после.")
                    else:
                        filter_complex = stack + "[v_out]"
                    if ad_file:
                        cmd = [self.ffmpeg_bin, "-y", "-ss", str(start_s), "-to", str(end_s), "-i", vid, "-i", ad_file,
                               "-filter_complex", filter_complex, "-map", "[v]", "-map", "[a]"] + \
                              video_enc_args(self.ffmpeg_bin, "ultrafast", 22, 60) + \
                              ["-c:a", "aac", "-b:a", "192k", out_name]
                    else:
                        cmd = [self.ffmpeg_bin, "-y", "-ss", str(start_s), "-to", str(end_s), "-i", vid,
                               "-filter_complex", filter_complex, "-map", "[v_out]", "-map", "0:a:0"] + \
                              video_enc_args(self.ffmpeg_bin, "ultrafast", 22, 60) + \
                              ["-c:a", "aac", "-b:a", "192k", out_name]
                    res = ffmpeg_run(cmd, self.ffmpeg_bin, self.log)
                    if res.returncode != 0:
                        self.log(f"[ОШИБКА] {os.path.basename(out_name)}: {res.stderr.strip()[-300:]}")
                        continue
                    if do_shorts_censor:
                        clean_wav, muted = self.mute_audio_data(out_name, shorts_sw_file)
                        if clean_wav and os.path.exists(clean_wav):
                            if muted > 0:
                                tmp_m = out_name + ".muted.mp4"
                                rm = _run_tracked([self.ffmpeg_bin, "-y", "-i", out_name, "-i", clean_wav,
                                                   "-map", "0:v:0", "-map", "1:a:0",
                                                   "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                                                   "-shortest", tmp_m])
                                if rm.returncode == 0:
                                    os.replace(tmp_m, out_name)
                            try: os.remove(clean_wav)
                            except Exception: pass

                self.root.after(0, lambda: messagebox.showinfo("Готово!", f"Shorts сохранены в:\n{out_dir}"))
            except CancelledError:
                self.log("[SHORTS] Остановлено пользователем.")
            except Exception as e:
                self.log(f"[ОШИБКА] {e}")
            finally:
                shutil.rmtree(job_dir, ignore_errors=True)
                self.root.after(0, self.set_busy, False)
        threading.Thread(target=worker, daemon=True).start()

    # ---------------- ВКЛАДКА 5: ТОЛЬКО ЦЕНЗОР ----------------
    def build_censor_tab(self):
        c_box = ttk.LabelFrame(self.tab_censor, text=" Видеофайл ", padding="10"); c_box.pack(fill=tk.X, pady=4)
        ttk.Label(c_box, text="Видео:").grid(row=0, column=0, sticky=tk.W)
        self.censor_input_entry = ttk.Entry(c_box, width=60); self.censor_input_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(c_box, text="Обзор...", command=self.browse_censor_input).grid(row=0, column=2)
        ttk.Label(c_box, text="Куда сохранить:").grid(row=1, column=0, sticky=tk.W)
        self.censor_output_entry = ttk.Entry(c_box, width=60); self.censor_output_entry.grid(row=1, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(c_box, text="Обзор...", command=self.browse_censor_output).grid(row=1, column=2)
        c_box.columnconfigure(1, weight=1)

        dict_c_box = ttk.LabelFrame(self.tab_censor, text=" Словарь матов ", padding="10"); dict_c_box.pack(fill=tk.X, pady=4)
        self.censor_swears_entry = ttk.Entry(dict_c_box, width=60); self.censor_swears_entry.grid(row=0, column=0, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(dict_c_box, text="Обзор...", command=self.browse_censor_swears).grid(row=0, column=1)
        dict_c_box.columnconfigure(0, weight=1)

        self.btn_run_censor_only = ttk.Button(self.tab_censor, text="🔇 ЗАГЛУШИТЬ МАТЫ В ЭТОМ ВИДЕО", command=self.start_censor_only)
        self.btn_run_censor_only.pack(fill=tk.X, pady=10, ipady=4)

    def browse_censor_input(self):
        fn = filedialog.askopenfilename(title="Выберите видео", filetypes=[("Видео", "*.mp4 *.mkv *.avi *.mov"), ("Все", "*.*")])
        if fn:
            self.censor_input_entry.delete(0, tk.END); self.censor_input_entry.insert(0, os.path.normpath(fn))
            d, b = os.path.split(fn); name, _ = os.path.splitext(b)
            self.censor_output_entry.delete(0, tk.END); self.censor_output_entry.insert(0, os.path.normpath(os.path.join(d, f"{name}_MUTED.mp4")))
            self.save_settings()

    def browse_censor_output(self):
        fn = filedialog.asksaveasfilename(title="Сохранить результат", defaultextension=".mp4", filetypes=[("MP4", "*.mp4")])
        if fn:
            self.censor_output_entry.delete(0, tk.END); self.censor_output_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def start_censor_only(self):
        self.save_settings()
        inp = self.censor_input_entry.get().strip(); out = self.censor_output_entry.get().strip()
        sw_file = self.censor_swears_entry.get().strip()
        if not inp or not out or not sw_file: messagebox.showerror("Ошибка", "Заполните все поля!"); return

        self.set_busy(True)
        def worker():
            try:
                clean_wav, muted = self.mute_audio_data(inp, sw_file)
                if clean_wav:
                    cmd_mux = [self.ffmpeg_bin, "-y", "-i", inp, "-i", clean_wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-map", "0:v:0", "-map", "1:a:0", "-shortest", out]
                    subprocess.run(cmd_mux, capture_output=True)
                    if os.path.exists(clean_wav): os.remove(clean_wav)
                else:
                    shutil.copyfile(inp, out)
                self.log(f"[УСПЕХ] Заглушено матов: {muted}. Файл: {out}")
                self.root.after(0, lambda: messagebox.showinfo("Готово!", f"Готово!\nЗаглушено слов: {muted}"))
            except Exception as e:
                self.log(f"[ОШИБКА] {e}")
            finally:
                self.root.after(0, self.set_busy, False)
        threading.Thread(target=worker, daemon=True).start()

    # ---------------- ВКЛАДКА 6: ТОЛЬКО БАННЕР ----------------
    def build_overlay_tab(self):
        o_box = ttk.LabelFrame(self.tab_overlay, text=" 1. Файлы ", padding="8"); o_box.pack(fill=tk.X, pady=4)
        ttk.Label(o_box, text="Исходное видео:").grid(row=0, column=0, sticky=tk.W)
        self.single_vid_entry = ttk.Entry(o_box, width=58); self.single_vid_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(o_box, text="Обзор...", command=self.browse_single_vid).grid(row=0, column=2)
        ttk.Label(o_box, text="Куда сохранить:").grid(row=1, column=0, sticky=tk.W)
        self.single_out_entry = ttk.Entry(o_box, width=58); self.single_out_entry.grid(row=1, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(o_box, text="Обзор...", command=self.browse_single_out).grid(row=1, column=2)
        ttk.Label(o_box, text="Картинка (PNG):").grid(row=2, column=0, sticky=tk.W)
        self.single_overlay_file_entry = ttk.Entry(o_box, width=58); self.single_overlay_file_entry.grid(row=2, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(o_box, text="Обзор...", command=self.browse_single_overlay_file).grid(row=2, column=2)
        o_box.columnconfigure(1, weight=1)

        pos_box = ttk.LabelFrame(self.tab_overlay, text=" 2. Позиция и размер баннера (картинка увеличится в 1.5x) ", padding="8"); pos_box.pack(fill=tk.X, pady=4)
        p_row = ttk.Frame(pos_box); p_row.pack(fill=tk.X, pady=3)
        ttk.Button(p_row, text="🔍 Указать баннер мышкой", command=lambda: self.open_interactive_detector(self.single_vid_entry.get(), is_single_tab=True)).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(p_row, text="X:").pack(side=tk.LEFT); self.single_x_entry = ttk.Entry(p_row, width=5); self.single_x_entry.insert(0, "1580"); self.single_x_entry.pack(side=tk.LEFT, padx=2)
        ttk.Label(p_row, text="Y:").pack(side=tk.LEFT); self.single_y_entry = ttk.Entry(p_row, width=5); self.single_y_entry.insert(0, "30"); self.single_y_entry.pack(side=tk.LEFT, padx=2)
        ttk.Label(p_row, text="W:").pack(side=tk.LEFT); self.single_w_entry = ttk.Entry(p_row, width=5); self.single_w_entry.insert(0, "290"); self.single_w_entry.pack(side=tk.LEFT, padx=2)
        ttk.Label(p_row, text="H:").pack(side=tk.LEFT); self.single_h_entry = ttk.Entry(p_row, width=5); self.single_h_entry.insert(0, "70"); self.single_h_entry.pack(side=tk.LEFT, padx=2)

        self.btn_run_single_overlay = ttk.Button(self.tab_overlay, text="▶ ЗАКРЫТЬ БАННЕР КАРТИНКОЙ (1.5x)", command=self.start_single_overlay)
        self.btn_run_single_overlay.pack(fill=tk.X, pady=10, ipady=4)

    def browse_single_vid(self):
        fn = filedialog.askopenfilename(title="Выберите видео", filetypes=[("Видео", "*.mp4 *.mkv *.avi *.mov"), ("Все", "*.*")])
        if fn:
            self.single_vid_entry.delete(0, tk.END); self.single_vid_entry.insert(0, os.path.normpath(fn))
            d, b = os.path.split(fn); name, _ = os.path.splitext(b)
            self.single_out_entry.delete(0, tk.END); self.single_out_entry.insert(0, os.path.normpath(os.path.join(d, f"{name}_OVERLAY.mp4")))
            self.save_settings()

    def browse_single_out(self):
        fn = filedialog.asksaveasfilename(title="Сохранить результат", defaultextension=".mp4", filetypes=[("MP4", "*.mp4")])
        if fn:
            self.single_out_entry.delete(0, tk.END); self.single_out_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_single_overlay_file(self):
        self.browse_overlay_file()

    def start_single_overlay(self):
        self.save_settings()
        vid = self.single_vid_entry.get().strip(); out = self.single_out_entry.get().strip()
        png = self.single_overlay_file_entry.get().strip()
        if not vid or not out or not png: messagebox.showerror("Ошибка", "Заполните все поля!"); return

        try:
            bx, by = int(self.single_x_entry.get()), int(self.single_y_entry.get())
            bw, bh = int(self.single_w_entry.get()), int(self.single_h_entry.get())
        except Exception: messagebox.showerror("Ошибка", "Координаты должны быть числами!"); return

        self.set_busy(True)
        def worker():
            try:
                real_png = remove_fake_checkerboard_transparency(png, self.log)
                target_w = int(bw * 1.5); target_h = int(bh * 1.5)
                cx_pt = bx + bw // 2; cy_pt = by + bh // 2
                pos_x = max(0, min(1920 - target_w, cx_pt - target_w // 2))
                pos_y = max(0, min(1080 - target_h, cy_pt - target_h // 2))

                filter_complex_str = f"[1:v]scale={target_w}:{target_h}[logo];[0:v][logo]overlay={pos_x}:{pos_y}[v_out]"
                cmd = [self.ffmpeg_bin, "-y", "-i", vid, "-i", real_png, "-filter_complex", filter_complex_str,
                       "-map", "[v_out]", "-map", "0:a?"] + video_enc_args(self.ffmpeg_bin, "faster", 20, None) + [
                       "-c:a", "copy", out]
                res = ffmpeg_run(cmd, self.ffmpeg_bin, self.log)
                if res.returncode != 0:
                    raise RuntimeError(f"FFmpeg ошибка:\n{res.stderr.strip()[-300:]}")
                self.log(f"[УСПЕХ] Готово: {out}")
                self.root.after(0, lambda: messagebox.showinfo("Готово!", "Баннер закрыт!"))
            except Exception as e:
                self.log(f"[ОШИБКА] {e}")
            finally:
                self.root.after(0, self.set_busy, False)
        threading.Thread(target=worker, daemon=True).start()

    # ---------------- ВКЛАДКА 7: ВСТАВКА РЕКЛАМЫ ----------------
    def build_ad_tab(self):
        f_box = ttk.LabelFrame(self.tab_ads, text=" 1. Файлы ", padding="8"); f_box.pack(fill=tk.X, pady=4)

        ttk.Label(f_box, text="Исходное видео:").grid(row=0, column=0, sticky=tk.W)
        self.ad_src_entry = ttk.Entry(f_box, width=58); self.ad_src_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_ad_src).grid(row=0, column=2)

        ttk.Label(f_box, text="Рекламный ролик:").grid(row=1, column=0, sticky=tk.W)
        self.ad_file_entry = ttk.Entry(f_box, width=58); self.ad_file_entry.grid(row=1, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_ad_file).grid(row=1, column=2)

        ttk.Label(f_box, text="Куда сохранить:").grid(row=2, column=0, sticky=tk.W)
        self.ad_out_entry = ttk.Entry(f_box, width=58); self.ad_out_entry.grid(row=2, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_ad_out).grid(row=2, column=2)
        f_box.columnconfigure(1, weight=1)

        t_box = ttk.LabelFrame(self.tab_ads, text=" 2. Тайминг вставки ", padding="8"); t_box.pack(fill=tk.X, pady=4)
        t_row = ttk.Frame(t_box); t_row.pack(fill=tk.X)
        ttk.Label(t_row, text="Вставить на:").pack(side=tk.LEFT)
        self.ad_time_entry = ttk.Entry(t_row, width=14); self.ad_time_entry.insert(0, "01:00.000"); self.ad_time_entry.pack(side=tk.LEFT, padx=6)
        self.ad_time_entry.bind("<KeyRelease>", self._update_ad_time_hint)
        ttk.Label(t_row, text="(мм:сс.мс — можно «01:00,5» или «60.25»)").pack(side=tk.LEFT)
        self.ad_time_hint = ttk.Label(t_row, text="", foreground="#00aa00")
        self.ad_time_hint.pack(side=tk.LEFT, padx=(10, 0))
        ttk.Label(t_box, text="Ролик встанет на указанной секунде и растянет видео на свою длину. Точность — до миллисекунд.",
                  font=("Arial", 8, "italic"), foreground="#00aa00").pack(anchor=tk.W, pady=(4, 0))
        self._update_ad_time_hint()

        self.btn_run_ad = ttk.Button(self.tab_ads, text="📢 ВСТАВИТЬ РЕКЛАМУ", command=self.start_ad_insert)
        self.btn_run_ad.pack(fill=tk.X, pady=10, ipady=6)

    def _update_ad_time_hint(self, event=None):
        t = parse_time_str(self.ad_time_entry.get())
        if t is None:
            self.ad_time_hint.config(text="не разобрал формат", foreground="#cc5555")
        else:
            self.ad_time_hint.config(text=f"= {t:.3f} с", foreground="#00aa00")


    def browse_ad_src(self):
        fn = filedialog.askopenfilename(title="Выберите видео", filetypes=[("Видео", "*.mp4 *.mkv *.mov *.avi"), ("Все", "*.*")])
        if fn:
            self.ad_src_entry.delete(0, tk.END); self.ad_src_entry.insert(0, os.path.normpath(fn))
            d, b = os.path.split(fn); name, _ = os.path.splitext(b)
            self.ad_out_entry.delete(0, tk.END); self.ad_out_entry.insert(0, os.path.normpath(os.path.join(d, f"{name}_WITH_AD.mp4")))
            self.save_settings()

    def browse_ad_file(self):
        fn = filedialog.askopenfilename(title="Выберите рекламный ролик", filetypes=[("Видео", "*.mp4 *.mov *.mkv"), ("Все", "*.*")])
        if fn:
            self.ad_file_entry.delete(0, tk.END); self.ad_file_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_ad_out(self):
        fn = filedialog.asksaveasfilename(title="Сохранить как", defaultextension=".mp4", filetypes=[("MP4", "*.mp4")])
        if fn:
            self.ad_out_entry.delete(0, tk.END); self.ad_out_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_ad_cut_file(self):
        fn = filedialog.askopenfilename(title="Выберите рекламный ролик", filetypes=[("Видео", "*.mp4 *.mov *.mkv"), ("Все", "*.*")])
        if fn:
            self.ad_cut_entry.delete(0, tk.END); self.ad_cut_entry.insert(0, os.path.normpath(fn))
            self.ad_cut_var.set(True)
            self.save_settings()

    def start_ad_insert(self):
        self.save_settings()
        src = self.ad_src_entry.get().strip()
        ad = self.ad_file_entry.get().strip()
        out = self.ad_out_entry.get().strip()
        if not src or not os.path.exists(src): messagebox.showerror("Ошибка", "Выберите исходное видео!"); return
        if not ad or not os.path.exists(ad): messagebox.showerror("Ошибка", "Выберите рекламный ролик!"); return
        if not out: messagebox.showerror("Ошибка", "Укажите куда сохранить!"); return
        at = parse_time_str(self.ad_time_entry.get())
        if at is None: messagebox.showerror("Ошибка", "Тайминг в формате 01:00.5 или 60.5"); return

        out_dir = os.path.dirname(os.path.abspath(out))
        if out_dir: os.makedirs(out_dir, exist_ok=True)

        self.set_busy(True)
        def worker():
            try:
                self.log(f"[РЕКЛАМА] Вставка на {format_time_ms(at)}...")
                insert_ad_at(src, ad, at, out, self.ffmpeg_bin, log_callback=self.log)
                ad_dur = probe_media(self.ffmpeg_bin, ad)[4] or 0.0
                shift_chapters_file(src, out, at, ad_dur, self.log)
                self.log(f"[РЕКЛАМА] Готово: {out}")
                self.root.after(0, lambda: messagebox.showinfo("Готово!", f"Реклама вставлена:\n{out}"))
            except Exception as e:
                self.log(f"[ОШИБКА] {e}")
                self.root.after(0, lambda msg=str(e): messagebox.showerror("Ошибка", msg))
            finally:
                self.root.after(0, self.set_busy, False)
        threading.Thread(target=worker, daemon=True).start()

    # ---------------- ВКЛАДКА 8: ОПИСАНИЕ ЧЕРЕЗ DEEPSEEK ----------------
    def build_desc_tab(self):
        d_box = ttk.LabelFrame(self.tab_desc, text=" 1. Готовый ролик ", padding="8"); d_box.pack(fill=tk.X, pady=4)

        ttk.Label(d_box, text="Видео:").grid(row=0, column=0, sticky=tk.W)
        self.desc_video_entry = ttk.Entry(d_box, width=58); self.desc_video_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(d_box, text="Обзор...", command=self.browse_desc_video).grid(row=0, column=2)

        ttk.Label(d_box, text="Куда сохранить:").grid(row=1, column=0, sticky=tk.W)
        self.desc_out_entry = ttk.Entry(d_box, width=58); self.desc_out_entry.grid(row=1, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(d_box, text="Обзор...", command=self.browse_desc_out).grid(row=1, column=2)
        d_box.columnconfigure(1, weight=1)

        k_box = ttk.LabelFrame(self.tab_desc, text=" 2. DeepSeek ", padding="8"); k_box.pack(fill=tk.X, pady=4)
        k_row = ttk.Frame(k_box); k_row.pack(fill=tk.X, pady=2)
        ttk.Label(k_row, text="API-ключ:").pack(side=tk.LEFT)
        self.deepseek_key_entry = ttk.Entry(k_row, width=46, show="*"); self.deepseek_key_entry.pack(side=tk.LEFT, padx=5)
        self.deepseek_show_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(k_row, text="показать", variable=self.deepseek_show_var,
                        command=lambda: self.deepseek_key_entry.config(show="" if self.deepseek_show_var.get() else "*")).pack(side=tk.LEFT)
        ttk.Label(k_box, text="Ключ берётся из поля или из переменной DEEPSEEK_API_KEY. Хранится в studio_config.json локально.",
                  font=("Arial", 8, "italic"), foreground="#00aa00").pack(anchor=tk.W, pady=(4, 0))

        m_box = ttk.LabelFrame(self.tab_desc, text=" 3. Что сгенерировать (расшифровка одна на всё) ", padding="8"); m_box.pack(fill=tk.X, pady=4)
        m_row = ttk.Frame(m_box); m_row.pack(fill=tk.X)
        self.desc_do_yt = tk.BooleanVar(value=True)
        self.desc_do_tg = tk.BooleanVar(value=True)
        self.desc_do_polls = tk.BooleanVar(value=True)
        ttk.Checkbutton(m_row, text="Описание для YouTube", variable=self.desc_do_yt).pack(side=tk.LEFT, padx=(0, 18))
        ttk.Checkbutton(m_row, text="Пост в Telegram", variable=self.desc_do_tg).pack(side=tk.LEFT, padx=(0, 18))
        ttk.Checkbutton(m_row, text="Опросы с таймингами", variable=self.desc_do_polls).pack(side=tk.LEFT)
        self.desc_do_thumb = tk.BooleanVar(value=True)
        ttk.Checkbutton(m_row, text="Промпт для превью", variable=self.desc_do_thumb).pack(side=tk.LEFT, padx=(18, 0))

        c_row = ttk.Frame(m_box); c_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(c_row, text="Свои факты (необязательно):").pack(side=tk.LEFT)
        self.desc_context_entry = ttk.Entry(c_row, width=52)
        self.desc_context_entry.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        ttk.Label(m_box, text="Например: «сегодня против стрея в 17:30, турнир». Модель не выдумывает того, чего нет в ролике.",
                  font=("Arial", 8, "italic"), foreground="#00aa00").pack(anchor=tk.W, pady=(2, 0))

        self.btn_run_desc = ttk.Button(self.tab_desc, text="🤖 СГЕНЕРИРОВАТЬ",
                                       command=self.start_desc_pipeline)
        self.btn_run_desc.pack(fill=tk.X, pady=10, ipady=6)

    def browse_desc_video(self):
        fn = filedialog.askopenfilename(title="Выберите готовый ролик", filetypes=[("Видео", "*.mp4 *.mkv *.mov"), ("Все", "*.*")])
        if fn:
            self.desc_video_entry.delete(0, tk.END); self.desc_video_entry.insert(0, os.path.normpath(fn))
            d, b = os.path.split(fn); name, _ = os.path.splitext(b)
            self.desc_out_entry.delete(0, tk.END); self.desc_out_entry.insert(0, os.path.normpath(os.path.join(d, f"{name}_описание.txt")))
            self.save_settings()

    def browse_desc_out(self):
        fn = filedialog.asksaveasfilename(title="Сохранить описание", defaultextension=".txt", filetypes=[("Текст", "*.txt")])
        if fn:
            self.desc_out_entry.delete(0, tk.END); self.desc_out_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def start_desc_pipeline(self):
        self.save_settings()
        vid = self.desc_video_entry.get().strip()
        out = self.desc_out_entry.get().strip()
        do_yt = self.desc_do_yt.get()
        do_tg = self.desc_do_tg.get()
        do_polls = self.desc_do_polls.get()
        do_thumb = self.desc_do_thumb.get() if hasattr(self, "desc_do_thumb") else False

        if not vid or not os.path.exists(vid):
            messagebox.showerror("Ошибка", "Выберите готовый ролик!"); return
        if not (do_yt or do_tg or do_polls or do_thumb):
            messagebox.showerror("Ошибка", "Отметь хотя бы один пункт — что генерировать"); return
        if do_yt and not out:
            messagebox.showerror("Ошибка", "Укажите куда сохранить описание!"); return
        if not WHISPER_AVAILABLE:
            messagebox.showerror("Ошибка", "faster-whisper не установлен — расшифровать нечем"); return
        key = (self.deepseek_key_entry.get().strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip())
        if not key:
            messagebox.showerror("Ошибка", "Впиши API-ключ DeepSeek или задай DEEPSEEK_API_KEY"); return

        if out:
            out_dir = os.path.dirname(os.path.abspath(out))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.abspath(vid))[0]
        tg_out = base + "_тг.txt"
        polls_out = base + "_опросы.txt"
        thumb_out = base + "_превью.txt"
        context = self.desc_context_entry.get().strip() if hasattr(self, "desc_context_entry") else ""

        self.set_busy(True)

        def show(answer):
            self.log("=" * 60)
            for line in (answer or "").splitlines():
                self.log(line)
            self.log("=" * 60)

        def worker():
            try:
                rows = transcribe_segments(vid, self.log)
                made = []
                if do_yt:
                    show(make_description(vid, out, key, self.log, rows=rows))
                    made.append(out)
                if do_tg:
                    show(make_tg_post(vid, tg_out, key, self.log, rows=rows, context=context))
                    made.append(tg_out)
                if do_polls:
                    show(make_polls(vid, polls_out, key, self.log, rows=rows))
                    made.append(polls_out)
                if do_thumb:
                    show(make_thumb_prompt(vid, thumb_out, key, self.log, rows=rows, context=context))
                    made.append(thumb_out)

                files = "\n".join(made)
                self.root.after(0, lambda: messagebox.showinfo("Готово!", f"Сохранено:\n{files}"))
                for p in made:
                    try:
                        os.startfile(p)
                    except Exception:
                        pass
            except Exception as e:
                self.log(f"[ОШИБКА] {e}")
                self.root.after(0, lambda msg=str(e): messagebox.showerror("Ошибка", msg))
            finally:
                self.root.after(0, self.set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    # ---------------- УМНЫЙ ЦЕНЗОР WHISPER ----------------
    def _deepseek_filter_swears(self, words, candidates, limit=1000):
        """Просит DeepSeek отсеять слова, которые только похожи на мат.
        Возвращает отфильтрованный список индексов. Без ключа или при ошибке — исходный."""
        key = ((self.deepseek_key_entry.get().strip() if hasattr(self, "deepseek_key_entry") else "")
               or os.environ.get("DEEPSEEK_API_KEY", "").strip())
        if not key or not candidates:
            if candidates and not key:
                self.log("[ЦЕНЗОР] Ключ DeepSeek не задан — проверяю без контекста.")
            return candidates

        work = candidates[:limit]
        if len(candidates) > limit:
            self.log(f"[ЦЕНЗОР] Кандидатов больше {limit} — остальные проверю локально.")

        keep = set()
        batch = 50
        for start in range(0, len(work), batch):
            chunk = work[start:start + batch]
            lines = []
            for n, idx in enumerate(chunk, 1):
                lo, hi = max(0, idx - 5), min(len(words), idx + 6)
                parts = []
                for j in range(lo, hi):
                    w = words[j][0]
                    parts.append(f"[{w}]" if j == idx else w)
                lines.append(f"{n}) " + " ".join(parts))

            prompt = (
                "Ниже куски речи стримера Dota 2. В каждом есть слово в квадратных скобках.\n"
                "Оставь ТОЛЬКО настоящий русский мат (корни хуй, пизд, еб/ёб, бля и их производные, а также пидор/пидар).\n"
                "НЕ оставляй: обычные слова, где мат только чудится (мандарин, корабля, требует, плохой, членство), "
                "игровые термины, а также мягкие и разговорные слова (жопа, хрен, хер, лох, урод, очко, дебил, дурак, сука, блин, чёрт).\n"
                "Ответь СТРОГО одной строкой: только номера подходящих строк через запятую (например: 2, 5, 14). "
                "Если настоящего мата нет — ответь NONE. Без пояснений.\n\n"
                + "\n".join(lines)
            )
            try:
                answer = deepseek_chat(prompt, key, max_tokens=300,
                                       system="Ты редактор нарезок Dota 2. Оставляешь для цензуры только настоящий мат.")
            except Exception as e:
                self.log(f"[ЦЕНЗОР] DeepSeek недоступен, оставляю локальную проверку: {e}")
                return candidates

            text = (answer or "").upper()
            found = {int(m.group()) for m in re.finditer(r"\d+", text) if 1 <= int(m.group()) <= len(chunk)}
            if not found and "NONE" not in text:
                keep.update(chunk)   # непонятный ответ — ничего не выкидываем
                continue
            for n, idx in enumerate(chunk, 1):
                if n in found:
                    keep.add(idx)

        keep.update(candidates[limit:])
        return sorted(keep)

    def mute_audio_data(self, video_path, swear_file_path):
        if not WHISPER_AVAILABLE:
            self.log("[ЦЕНЗОР] faster-whisper не установлен. Пропуск цензуры.")
            return None, 0

        swear_dict = load_user_swears(swear_file_path)
        if not swear_dict:
            self.log("[ЦЕНЗОР] Словарь матов пуст или не найден.")
            return None, 0

        temp_wav = os.path.join(TEMP_DIR, f"censor_in_{os.getpid()}_{int(time.time()*1000)}.wav")
        out_clean_wav = os.path.join(TEMP_DIR, f"censor_out_{os.getpid()}_{int(time.time()*1000)}.wav")

        try:
            check_cancelled()
            self.log("[ЦЕНЗОР] Экспорт аудиодорожки для анализа речи...")
            cmd = [self.ffmpeg_bin, "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", temp_wav]
            res_exp = _run_tracked(cmd)
            if res_exp.returncode != 0:
                raise RuntimeError(f"FFmpeg не смог вытащить аудио: {ffmpeg_reason(res_exp.stderr)}")

            rate, audio_data = wavfile.read(temp_wav)
            total_duration_sec = len(audio_data) / float(rate)

            self.log(f"[ЦЕНЗОР] Запуск Whisper (модель: {WHISPER_MODEL_NAME})...")
            model = get_whisper_model()

            self.log(f"[ЦЕНЗОР] Распознавание речи ({int(total_duration_sec//60)} мин)...")
            segments, info = model.transcribe(temp_wav, language="ru", word_timestamps=True, vad_filter=True, beam_size=1)

            words = []
            for seg in segments:
                check_cancelled()
                for w in (seg.words or []):
                    txt = (w.word or "").strip()
                    if txt:
                        words.append((txt, float(w.start), float(w.end)))

            candidates = [i for i, (txt, _, _) in enumerate(words) if is_bad_word(txt, swear_dict)]
            self.log(f"[ЦЕНЗОР] Кандидатов на мат: {len(candidates)} из {len(words)} слов.")
            approved = self._deepseek_filter_swears(words, candidates)
            if len(approved) != len(candidates):
                self.log(f"[ЦЕНЗОР] DeepSeek отсеял ложные срабатывания: {len(candidates)} -> {len(approved)}.")

            # Редактируем буфер на месте — экономит ~1.3 ГБ RAM на 2-часовом стерео WAV
            if not audio_data.flags.writeable:
                audio_data = audio_data.copy()
            clean_audio = audio_data
            muted_count = 0
            max_fade_len = int(0.015 * rate)

            for n, idx in enumerate(approved):
                if n and n % 100 == 0:
                    pct = min(99.0, (idx / max(1, len(words))) * 100.0)
                    self.log(f"[ЦЕНЗОР ПРОГРЕСС] {pct:.0f}% | Заглушено: {muted_count}")

                txt, w_start, w_end = words[idx]
                dur = w_end - w_start
                # Whisper иногда растягивает таймкод слова после паузы на 1-2 с — прижимаем к концу
                if dur > 0.75:
                    w_start = w_end - 0.60
                    dur = 0.60
                elif dur < 0.04:
                    mid = (w_start + w_end) * 0.5
                    w_start, w_end = max(0.0, mid - 0.08), min(total_duration_sec, mid + 0.08)
                    dur = w_end - w_start

                # Не залезаем на соседние слова и оставляем короткий контур начала/конца,
                # чтобы слово было зацензурено, но речь оставалась понятной
                onset = min(0.04, dur * 0.15)
                tail = min(0.02, dur * 0.08)
                s_time = max(0.0, w_start + onset)
                e_time = min(total_duration_sec, w_end - tail)
                if idx > 0:
                    s_time = max(s_time, words[idx - 1][2])
                if idx + 1 < len(words):
                    e_time = min(e_time, words[idx + 1][1])
                if e_time - s_time < 0.04:
                    s_time = max(0.0, w_start)
                    e_time = min(total_duration_sec, w_end)

                s_idx = int(s_time * rate)
                e_idx = int(e_time * rate)
                span = e_idx - s_idx
                if span <= 4:
                    continue

                muted_count += 1
                fade_len = min(max_fade_len, span // 3)
                if fade_len > 0:
                    fade_out = np.linspace(1.0, 0.0, fade_len)
                    fade_in = np.linspace(0.0, 1.0, fade_len)
                    if len(clean_audio.shape) == 2:
                        clean_audio[s_idx : s_idx + fade_len, :] = (clean_audio[s_idx : s_idx + fade_len, :].T * fade_out).T
                        clean_audio[s_idx + fade_len : e_idx - fade_len, :] = 0
                        clean_audio[e_idx - fade_len : e_idx, :] = (clean_audio[e_idx - fade_len : e_idx, :].T * fade_in).T
                    else:
                        clean_audio[s_idx : s_idx + fade_len] = clean_audio[s_idx : s_idx + fade_len] * fade_out
                        clean_audio[s_idx + fade_len : e_idx - fade_len] = 0
                        clean_audio[e_idx - fade_len : e_idx] = clean_audio[e_idx - fade_len : e_idx] * fade_in
                else:
                    clean_audio[s_idx:e_idx] = 0

            self.log(f"[ЦЕНЗОР УСПЕХ] Анализ завершен! Заглушено матов: {muted_count}")
            wavfile.write(out_clean_wav, rate, clean_audio)
            return out_clean_wav, muted_count

        except CancelledError:
            raise
        except Exception as e:
            self.log(f"[ЦЕНЗОР ОШИБКА] {str(e)}")
            return None, 0
        finally:
            if os.path.exists(temp_wav):
                try: os.remove(temp_wav)
                except Exception: pass

    # ---------------- ОБЩИЕ ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ ----------------
    def browse_overlay_file(self):
        fn = filedialog.askopenfilename(title="Выберите PNG", filetypes=[("PNG", "*.png"), ("Все", "*.*")])
        if fn:
            entries = [
                getattr(self, 'overlay_file_entry', None),
                getattr(self, 'single_overlay_file_entry', None),
                getattr(self, 'clips_png_entry', None)
            ]
            for e in entries:
                if e is not None:
                    e.delete(0, tk.END)
                    e.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_swears_file(self):
        fn = filedialog.askopenfilename(title="Выберите словарь", filetypes=[("Text", "*.txt"), ("Все", "*.*")])
        if fn:
            entries = [
                getattr(self, 'swears_file_entry', None),
                getattr(self, 'censor_swears_entry', None),
                getattr(self, 'clips_swears_entry', None),
                getattr(self, 'shorts_swears_entry', None)
            ]
            for e in entries:
                if e is not None:
                    e.delete(0, tk.END)
                    e.insert(0, os.path.normpath(fn))
            self.save_settings()

    def browse_censor_swears(self):
        self.browse_swears_file()

    def on_cut_slider(self, val):
        m = int(float(val))
        txt = f"Длина ролика: {m} минут ({m//60}ч {m%60}м)" if m >= 60 else f"Длина ролика: {m} минут"
        self.target_label.config(text=txt)

    def set_cut_duration(self, mins):
        self.cut_slider.set(mins); self.on_cut_slider(mins)

    def on_shorts_slider(self, val):
        self.shorts_dur_lbl.config(text=f"Длина: {int(float(val))} сек")

    def toggle_mode_view(self):
        if self.series_mode_var.get() == "series":
            self.single_frame.pack_forget(); self.series_frame.pack(fill=tk.X, pady=4)
        else:
            self.series_frame.pack_forget(); self.single_frame.pack(fill=tk.X, pady=4)

    def get_parsed_maps(self):
        if self.series_mode_var.get() == "single":
            s = parse_time_str(self.start_time_entry.get()) or 0.0
            e = parse_time_str(self.end_time_entry.get())
            return [(1, s, e)]

        raw_pairs = [
            (self.m1_s.get(), self.m1_e.get()),
            (self.m2_s.get(), self.m2_e.get()),
            (self.m3_s.get(), self.m3_e.get()),
            (self.m4_s.get(), self.m4_e.get()),
            (self.m5_s.get(), self.m5_e.get())
        ]
        maps = []
        for idx, (rs, re_t) in enumerate(raw_pairs):
            s = parse_time_str(rs); e = parse_time_str(re_t)
            if s is not None and e is not None and e > s: maps.append((idx + 1, s, e))
        return maps

    def open_tk_roi_selector(self, video_path, title, on_select, overlays=None, initial_box=None):
        """Встроенный быстрый селектор области на Tkinter с ползунком перемотки по видео (без фризов GUI)."""
        if not PIL_AVAILABLE:
            messagebox.showerror("Ошибка", "Pillow (PIL) не установлен!")
            return

        win = tk.Toplevel(self.root)
        win.title(f"{title} — выделите мышкой и нажмите Enter")
        win.configure(bg="#181818")
        win.transient(self.root)

        top_bar = ttk.Frame(win, padding=(8, 6))
        top_bar.pack(fill=tk.X)
        time_lbl = ttk.Label(top_bar, text="Загрузка кадра...", width=20)
        time_lbl.pack(side=tk.LEFT)
        scrub_var = tk.DoubleVar(value=0.0)
        scrub = ttk.Scale(top_bar, from_=0.0, to=100.0, orient=tk.HORIZONTAL, variable=scrub_var)
        scrub.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

        max_cw, max_ch = 1120, 630
        canvas = tk.Canvas(win, width=960, height=540, bg="#101010", highlightthickness=0, cursor="crosshair")
        canvas.pack(padx=8, pady=4)

        bot_bar = ttk.Frame(win, padding=(8, 6))
        bot_bar.pack(fill=tk.X)
        coord_lbl = ttk.Label(bot_bar, text="Выделите область левой кнопкой мыши (ползунок сверху — смена кадра)")
        coord_lbl.pack(side=tk.LEFT)

        state = {
            "orig_w": 1920, "orig_h": 1080, "disp_w": 960, "disp_h": 540,
            "scale": 0.5, "dur": 100.0, "photo": None,
            "start": None, "rect_id": None, "sel_orig": initial_box,
            "req_seq": 0, "after_id": None, "closed": False,
        }

        def _draw_overlays():
            canvas.delete("ov")
            sc = state["scale"]
            for (ox, oy, ow, oh, col, lbl) in (overlays or []):
                x1, y1 = int(ox * sc), int(oy * sc)
                x2, y2 = int((ox + ow) * sc), int((oy + oh) * sc)
                canvas.create_rectangle(x1, y1, x2, y2, outline=col, width=2, tags="ov")
                if lbl:
                    canvas.create_text(max(4, x1 + 4), max(12, y1 - 8), text=lbl, fill=col,
                                       anchor="w", font=("Segoe UI", 9, "bold"), tags="ov")
            if state["sel_orig"]:
                sx, sy, sw, sh = state["sel_orig"]
                x1, y1 = int(sx * sc), int(sy * sc)
                x2, y2 = int((sx + sw) * sc), int((sy + sh) * sc)
                state["rect_id"] = canvas.create_rectangle(x1, y1, x2, y2, outline="#00ff66", width=3, tags="ov")
                coord_lbl.config(text=f"Выбрано: X={sx}, Y={sy}, W={sw}, H={sh} px")

        def _apply_frame(pil_img, sec):
            if state["closed"] or not win.winfo_exists():
                return
            ow, oh = pil_img.size
            sc = min(max_cw / float(ow), max_ch / float(oh), 1.0)
            dw, dh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
            state["orig_w"], state["orig_h"] = ow, oh
            state["disp_w"], state["disp_h"] = dw, dh
            state["scale"] = sc
            disp = pil_img.resize((dw, dh), Image.Resampling.BILINEAR) if sc < 1.0 else pil_img
            photo = ImageTk.PhotoImage(disp)
            state["photo"] = photo
            canvas.config(width=dw, height=dh)
            canvas.delete("bg")
            canvas.create_image(0, 0, anchor="nw", image=photo, tags="bg")
            canvas.tag_lower("bg")
            _draw_overlays()
            time_lbl.config(text=f"Кадр: {format_time_hms(sec)}")

        def _load_frame_async(sec):
            state["req_seq"] += 1
            seq = state["req_seq"]
            time_lbl.config(text=f"Кадр {format_time_hms(sec)}...")
            def _bg():
                im = extract_frame_pil_fast(self.ffmpeg_bin, video_path, sec)
                if im is not None and seq == state["req_seq"] and not state["closed"]:
                    self.root.after(0, lambda i=im, s=sec: _apply_frame(i, s))
            threading.Thread(target=_bg, daemon=True).start()

        def _on_scrub(_val=None):
            if state["after_id"] is not None:
                try:
                    win.after_cancel(state["after_id"])
                except Exception:
                    pass
            sec = scrub_var.get()
            time_lbl.config(text=f"Кадр: {format_time_hms(sec)}")
            state["after_id"] = win.after(180, lambda s=sec: _load_frame_async(s))

        def _on_down(e):
            state["start"] = (max(0, min(state["disp_w"], e.x)), max(0, min(state["disp_h"], e.y)))
            canvas.delete("sel")

        def _on_drag(e):
            if not state["start"]:
                return
            x0, y0 = state["start"]
            x1 = max(0, min(state["disp_w"], e.x))
            y1 = max(0, min(state["disp_h"], e.y))
            canvas.delete("sel")
            canvas.create_rectangle(x0, y0, x1, y1, outline="#00ff66", width=3, tags="sel")
            sc = state["scale"] or 1.0
            rx, ry = int(min(x0, x1) / sc), int(min(y0, y1) / sc)
            rw, rh = int(abs(x1 - x0) / sc), int(abs(y1 - y0) / sc)
            state["sel_orig"] = (rx, ry, rw, rh)
            coord_lbl.config(text=f"Выбрано: X={rx}, Y={ry}, W={rw}, H={rh} px")

        def _confirm(_e=None):
            state["closed"] = True
            sel = state["sel_orig"]
            ow, oh = state["orig_w"], state["orig_h"]
            win.destroy()
            if sel and sel[2] > 5 and sel[3] > 5:
                on_select(sel[0], sel[1], sel[2], sel[3], ow, oh)

        def _cancel(_e=None):
            state["closed"] = True
            win.destroy()

        canvas.bind("<ButtonPress-1>", _on_down)
        canvas.bind("<B1-Motion>", _on_drag)
        ttk.Button(bot_bar, text="Отмена (Esc)", command=_cancel).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(bot_bar, text="✓ Сохранить (Enter)", command=_confirm).pack(side=tk.RIGHT)
        win.bind("<Return>", _confirm)
        win.bind("<Escape>", _cancel)
        win.protocol("WM_DELETE_WINDOW", _cancel)

        # В фоне узнаём длительность и грузим кадр с 35% видео (без фриза главного окна)
        def _init_probe():
            _, _, _, _, dur = probe_media(self.ffmpeg_bin, video_path)
            dur = float(dur or 120.0)
            init_t = min(max(1.0, dur * 0.35), max(0.0, dur - 1.0))
            def _setup_scrub():
                if state["closed"] or not win.winfo_exists():
                    return
                state["dur"] = dur
                scrub.config(to=max(1.0, dur))
                scrub_var.set(init_t)
                scrub.config(command=_on_scrub)
                _load_frame_async(init_t)
            self.root.after(0, _setup_scrub)
        threading.Thread(target=_init_probe, daemon=True).start()

    def open_interactive_chat_selector(self, is_react=False):
        video_p = (self.react_input_entry.get() if is_react else self.cut_input_entry.get()).strip()
        if not video_p or not os.path.exists(video_p): messagebox.showerror("Ошибка", "Сначала выберите видео!"); return
        try:
            if is_react:
                cur_x = int(self.react_chat_x_entry.get()); cur_y = int(self.react_chat_y_entry.get())
                cur_w = int(self.react_chat_w_entry.get()); ch_h = int(self.react_chat_h_entry.get())
            else:
                cur_x = int(self.cut_chat_x_entry.get()); cur_y = int(self.cut_chat_y_entry.get())
                cur_w = int(self.cut_chat_w_entry.get()); ch_h = int(self.cut_chat_h_entry.get())
        except Exception:
            cur_x, cur_y, cur_w, ch_h = 35, 240, 340, 550

        overlays = [(cur_x, cur_y, cur_w, ch_h, "#ffdd00", "TWITCH CHAT")]
        def _on_pick(ux, uy, uw, uh, _fw, _fh):
            final_x, final_y, final_w, final_h = (ux, uy, uw, uh) if (uw > 40 and uh > 40) else (cur_x, cur_y, cur_w, ch_h)
            if is_react:
                self.react_chat_x_entry.delete(0, tk.END); self.react_chat_x_entry.insert(0, str(final_x))
                self.react_chat_y_entry.delete(0, tk.END); self.react_chat_y_entry.insert(0, str(final_y))
                self.react_chat_w_entry.delete(0, tk.END); self.react_chat_w_entry.insert(0, str(final_w))
                self.react_chat_h_entry.delete(0, tk.END); self.react_chat_h_entry.insert(0, str(final_h))
            else:
                self.cut_chat_x_entry.delete(0, tk.END); self.cut_chat_x_entry.insert(0, str(final_x))
                self.cut_chat_y_entry.delete(0, tk.END); self.cut_chat_y_entry.insert(0, str(final_y))
                self.cut_chat_w_entry.delete(0, tk.END); self.cut_chat_w_entry.insert(0, str(final_w))
                self.cut_chat_h_entry.delete(0, tk.END); self.cut_chat_h_entry.insert(0, str(final_h))
            self.save_settings()
            self.log(f"[ЧАТ] Положение зафиксировано: X={final_x}, Y={final_y}, {final_w}x{final_h} px")
        self.open_tk_roi_selector(video_p, "Положение чата Twitch", on_select=_on_pick,
                                  overlays=overlays, initial_box=(cur_x, cur_y, cur_w, ch_h))

    def open_interactive_detector(self, video_path, is_single_tab=False, is_react_tab=False):
        if not video_path or not os.path.exists(video_path): messagebox.showerror("Ошибка", "Сначала выберите видео!"); return
        try:
            if is_react_tab:
                cur_x = int(self.react_x_entry.get()); cur_y = int(self.react_y_entry.get())
                cur_w = int(self.react_w_entry.get()); cur_h = int(self.react_h_entry.get())
            elif is_single_tab:
                cur_x = int(self.single_x_entry.get()); cur_y = int(self.single_y_entry.get())
                cur_w = int(self.single_w_entry.get()); cur_h = int(self.single_h_entry.get())
            else:
                cur_x = int(self.cut_x_entry.get()); cur_y = int(self.cut_y_entry.get())
                cur_w = int(self.cut_w_entry.get()); cur_h = int(self.cut_h_entry.get())
            box = (cur_x, cur_y, cur_w, cur_h)
        except Exception:
            box = (1580, 30, 290, 70)

        overlays = [(box[0], box[1], box[2], box[3], "#00ff88", "БАННЕР")]
        def _on_pick(ux, uy, uw, uh, _fw, _fh):
            fx, fy, fw, fh = (ux, uy, uw, uh) if (uw > 20 and uh > 15) else box
            if is_react_tab:
                self.react_x_entry.delete(0, tk.END); self.react_x_entry.insert(0, str(fx))
                self.react_y_entry.delete(0, tk.END); self.react_y_entry.insert(0, str(fy))
                self.react_w_entry.delete(0, tk.END); self.react_w_entry.insert(0, str(fw))
                self.react_h_entry.delete(0, tk.END); self.react_h_entry.insert(0, str(fh))
            elif is_single_tab:
                self.single_x_entry.delete(0, tk.END); self.single_x_entry.insert(0, str(fx))
                self.single_y_entry.delete(0, tk.END); self.single_y_entry.insert(0, str(fy))
                self.single_w_entry.delete(0, tk.END); self.single_w_entry.insert(0, str(fw))
                self.single_h_entry.delete(0, tk.END); self.single_h_entry.insert(0, str(fh))
            else:
                self.cut_x_entry.delete(0, tk.END); self.cut_x_entry.insert(0, str(fx))
                self.cut_y_entry.delete(0, tk.END); self.cut_y_entry.insert(0, str(fy))
                self.cut_w_entry.delete(0, tk.END); self.cut_w_entry.insert(0, str(fw))
                self.cut_h_entry.delete(0, tk.END); self.cut_h_entry.insert(0, str(fh))
            self.save_settings()
            self.log(f"[КАЛИБРОВКА БАННЕРА] Сохранены координаты: X={fx}, Y={fy}, W={fw}, H={fh} (оверлей 1.5x: {int(fw*1.5)}x{int(fh*1.5)} px)")
        self.open_tk_roi_selector(video_path, "Положение баннера FONBET", on_select=_on_pick,
                                  overlays=overlays, initial_box=box)

    # ---------------- ВКЛАДКА 9: ПРОЗРАЧНЫЙ ЧАТ ИЗ JSON ----------------
    def build_chat_json_tab(self):
        f_box = ttk.LabelFrame(self.tab_chat_json, text=" 1. Файл чата TwitchDownloader (.json) ", padding="8")
        f_box.pack(fill=tk.X, pady=4)

        ttk.Label(f_box, text="JSON чата:").grid(row=0, column=0, sticky=tk.W)
        self.chat_json_in_entry = ttk.Entry(f_box, width=58)
        self.chat_json_in_entry.grid(row=0, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_chat_json_in).grid(row=0, column=2)

        ttk.Label(f_box, text="Куда сохранить (.mov / .webm):").grid(row=1, column=0, sticky=tk.W)
        self.chat_json_out_entry = ttk.Entry(f_box, width=58)
        self.chat_json_out_entry.grid(row=1, column=1, padx=5, pady=2, sticky=tk.EW)
        ttk.Button(f_box, text="Обзор...", command=self.browse_chat_json_out).grid(row=1, column=2)
        f_box.columnconfigure(1, weight=1)

        s_box = ttk.LabelFrame(self.tab_chat_json, text=" 2. Размер, шрифт и диапазон ", padding="8")
        s_box.pack(fill=tk.X, pady=4)

        r1 = ttk.Frame(s_box); r1.pack(fill=tk.X, pady=2)
        ttk.Label(r1, text="Ширина:").pack(side=tk.LEFT)
        self.chat_json_w_entry = ttk.Entry(r1, width=6); self.chat_json_w_entry.insert(0, "400"); self.chat_json_w_entry.pack(side=tk.LEFT, padx=(3, 10))
        ttk.Label(r1, text="Высота:").pack(side=tk.LEFT)
        self.chat_json_h_entry = ttk.Entry(r1, width=6); self.chat_json_h_entry.insert(0, "650"); self.chat_json_h_entry.pack(side=tk.LEFT, padx=(3, 10))
        ttk.Label(r1, text="Шрифт (px):").pack(side=tk.LEFT)
        self.chat_json_font_entry = ttk.Entry(r1, width=5); self.chat_json_font_entry.insert(0, "20"); self.chat_json_font_entry.pack(side=tk.LEFT, padx=(3, 10))
        ttk.Label(r1, text="FPS:").pack(side=tk.LEFT)
        self.chat_json_fps_var = tk.StringVar(value="15")
        ttk.Combobox(r1, textvariable=self.chat_json_fps_var, state="readonly", width=5,
                     values=["10", "15", "30"]).pack(side=tk.LEFT, padx=3)

        r2 = ttk.Frame(s_box); r2.pack(fill=tk.X, pady=2)
        ttk.Label(r2, text="Отрезок (опционально) — С:").pack(side=tk.LEFT)
        self.chat_json_start_entry = ttk.Entry(r2, width=10); self.chat_json_start_entry.insert(0, "00:00:00"); self.chat_json_start_entry.pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(r2, text="По (пусто = весь VOD):").pack(side=tk.LEFT)
        self.chat_json_end_entry = ttk.Entry(r2, width=10); self.chat_json_end_entry.pack(side=tk.LEFT, padx=4)

        o_box = ttk.LabelFrame(self.tab_chat_json, text=" 3. Оформление и эмоуты ", padding="8")
        o_box.pack(fill=tk.X, pady=4)
        self.chat_json_emotes_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(o_box, text="🎨 Эмоуты Twitch + 7TV + BTTV + FFZ (кэшируются локально)",
                        variable=self.chat_json_emotes_var).pack(anchor=tk.W, pady=1)
        self.chat_json_anim_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(o_box, text="🎞 Анимировать эмоуты (GIF / WebP)",
                        variable=self.chat_json_anim_var).pack(anchor=tk.W, pady=1)
        self.chat_json_outline_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(o_box, text="🛡 Чёрная обводка ников и текста (чтобы читалось поверх игры без фона)",
                        variable=self.chat_json_outline_var).pack(anchor=tk.W, pady=1)
        self.chat_json_autofill_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(o_box, text="📎 После рендера сразу подставить файл в «1 · Монтаж» (поле «Видео чата»)",
                        variable=self.chat_json_autofill_var).pack(anchor=tk.W, pady=1)

        ttk.Label(o_box,
                  text="Формат .mov (QuickTime Animation RGBA) — 100% прозрачный фон, быстрый рендер, работает в Монтаже, Premiere, CapCut и DaVinci.",
                  font=("Arial", 8, "italic"), foreground="#00aa00").pack(anchor=tk.W, pady=(4, 0))

        btn_row = ttk.Frame(self.tab_chat_json)
        btn_row.pack(fill=tk.X, pady=8)
        ttk.Button(btn_row, text="👁 Превью кадра", command=self.preview_chat_json).pack(side=tk.LEFT, padx=(0, 8), ipady=5)
        self.btn_run_chat_json = ttk.Button(btn_row, text="▶ СДЕЛАТЬ ПРОЗРАЧНЫЙ ЧАТ (.MOV)", command=self.start_chat_json_render)
        self.btn_run_chat_json.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5)

    def browse_chat_json_in(self):
        fn = filedialog.askopenfilename(title="Выберите JSON чата TwitchDownloader",
                                        filetypes=[("JSON чата", "*.json"), ("Все", "*.*")])
        if fn:
            self.chat_json_in_entry.delete(0, tk.END)
            self.chat_json_in_entry.insert(0, os.path.normpath(fn))
            d, b = os.path.split(fn)
            name, _ = os.path.splitext(b)
            self.chat_json_out_entry.delete(0, tk.END)
            self.chat_json_out_entry.insert(0, os.path.normpath(os.path.join(d, f"{name}_TRANSPARENT.mov")))
            self.save_settings()

    def browse_chat_json_out(self):
        fn = filedialog.asksaveasfilename(title="Сохранить прозрачный чат", defaultextension=".mov",
                                          filetypes=[("QuickTime RGBA (.mov)", "*.mov"), ("WebM VP9 Alpha (.webm)", "*.webm")])
        if fn:
            self.chat_json_out_entry.delete(0, tk.END)
            self.chat_json_out_entry.insert(0, os.path.normpath(fn))
            self.save_settings()

    def preview_chat_json(self):
        jp = self.chat_json_in_entry.get().strip()
        if not jp or not os.path.exists(jp):
            messagebox.showerror("Ошибка", "Сначала выберите JSON чата!")
            return
        if not PIL_AVAILABLE:
            messagebox.showerror("Ошибка", "Pillow (PIL) не установлен!")
            return
        try:
            w = max(160, int(self.chat_json_w_entry.get()))
            h = max(160, int(self.chat_json_h_entry.get()))
            fsize = max(10, int(self.chat_json_font_entry.get()))
        except Exception:
            messagebox.showerror("Ошибка", "Ширина, высота и шрифт должны быть числами!")
            return
        use_em = self.chat_json_emotes_var.get()
        outl = self.chat_json_outline_var.get()

        def worker():
            try:
                rgba = render_transparent_chat_preview(jp, width=w, height=h, font_size=fsize,
                                                       use_emotes=use_em, outline=outl, log=self.log)
                # Подложка-шахматка для наглядного показа прозрачности в превью
                bg = Image.new("RGBA", (w, h), (42, 46, 54, 255))
                dr = ImageDraw.Draw(bg)
                cell = 16
                for yy in range(0, h, cell):
                    for xx in range(0, w, cell):
                        if ((xx // cell) + (yy // cell)) % 2 == 0:
                            dr.rectangle([xx, yy, xx + cell - 1, yy + cell - 1], fill=(56, 61, 72, 255))
                bg.alpha_composite(rgba)

                def _show():
                    win = tk.Toplevel(self.root)
                    win.title(f"Превью прозрачного чата ({w}x{h})")
                    photo = ImageTk.PhotoImage(bg)
                    lbl = ttk.Label(win, image=photo)
                    lbl.image = photo
                    lbl.pack(padx=8, pady=8)
                self.root.after(0, _show)
            except Exception as e:
                self.log(f"[ЧАТ-JSON] Ошибка превью: {e}")
                self.root.after(0, lambda msg=str(e): messagebox.showerror("Ошибка превью", msg))

        threading.Thread(target=worker, daemon=True).start()

    def start_chat_json_render(self):
        jp = self.chat_json_in_entry.get().strip()
        outp = self.chat_json_out_entry.get().strip()
        if not jp or not os.path.exists(jp):
            messagebox.showerror("Ошибка", "Выберите JSON чата!")
            return
        if not outp:
            messagebox.showerror("Ошибка", "Укажите путь сохранения (.mov или .webm)!")
            return
        if not PIL_AVAILABLE:
            messagebox.showerror("Ошибка", "Pillow (PIL) не установлен!")
            return
        try:
            w = max(160, int(self.chat_json_w_entry.get()) & ~1)
            h = max(160, int(self.chat_json_h_entry.get()) & ~1)
            fsize = max(10, int(self.chat_json_font_entry.get()))
            fps = int(self.chat_json_fps_var.get())
        except Exception:
            messagebox.showerror("Ошибка", "Ширина, высота, шрифт и FPS должны быть числами!")
            return

        start_s = parse_time_str(self.chat_json_start_entry.get()) or 0.0
        end_s = parse_time_str(self.chat_json_end_entry.get())
        use_em = self.chat_json_emotes_var.get()
        anim_em = self.chat_json_anim_var.get()
        outl = self.chat_json_outline_var.get()
        autofill = self.chat_json_autofill_var.get()

        out_dir = os.path.dirname(os.path.abspath(outp))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        self.save_settings()
        self.set_busy(True)

        def worker():
            try:
                saved = render_transparent_chat_video(
                    jp, outp, self.ffmpeg_bin,
                    width=w, height=h, font_size=fsize, fps=fps,
                    start_s=start_s, end_s=end_s,
                    use_emotes=use_em, animate_emotes=anim_em, outline=outl,
                    log=self.log,
                    progress_cb=self.set_progress,
                )
                if autofill and hasattr(self, "cut_chat_vid_entry"):
                    def _fill():
                        self.cut_chat_vid_entry.delete(0, tk.END)
                        self.cut_chat_vid_entry.insert(0, os.path.normpath(saved))
                        if hasattr(self, "use_chat_var"):
                            self.use_chat_var.set(True)
                        self.save_settings()
                    self.root.after(0, _fill)
                self.root.after(0, lambda p=saved: messagebox.showinfo(
                    "Готово!", f"Прозрачный чат сохранён:\n{p}"
                ))
            except CancelledError:
                self.log("[ЧАТ-JSON] Рендер чата остановлен пользователем.")
            except Exception as e:
                err_msg = str(e)
                self.log(f"[ЧАТ-JSON] Ошибка: {err_msg}")
                self.root.after(0, lambda msg=err_msg: messagebox.showerror("Ошибка", msg))
            finally:
                self.root.after(0, self.set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def stop_current_task(self):
        self.log("[СИСТЕМА] Запрошена остановка задачи...")
        request_cancel()
        if hasattr(self, "btn_stop"):
            self.btn_stop.config(state=tk.DISABLED)

    def set_busy(self, busy=True):
        if busy:
            reset_cancel()
            self.btn_run_cutter.config(state=tk.DISABLED); self.btn_run_react.config(state=tk.DISABLED)
            self.btn_run_censor_only.config(state=tk.DISABLED); self.btn_run_single_overlay.config(state=tk.DISABLED)
            self.btn_run_clips.config(state=tk.DISABLED); self.btn_run_shorts.config(state=tk.DISABLED)
            if hasattr(self, "btn_run_ad"): self.btn_run_ad.config(state=tk.DISABLED)
            if hasattr(self, "btn_run_desc"): self.btn_run_desc.config(state=tk.DISABLED)
            if hasattr(self, "btn_run_chat_json"): self.btn_run_chat_json.config(state=tk.DISABLED)
            if hasattr(self, "btn_plan_cutter"): self.btn_plan_cutter.config(state=tk.DISABLED)
            if hasattr(self, "btn_detect_maps"): self.btn_detect_maps.config(state=tk.DISABLED)
            if hasattr(self, "btn_stop"): self.btn_stop.config(state=tk.NORMAL)
            self.set_progress(1.0, "Выполняется задача...", None)
            self._set_keep_awake(True)
        else:
            self.btn_run_cutter.config(state=tk.NORMAL); self.btn_run_react.config(state=tk.NORMAL)
            self.btn_run_censor_only.config(state=tk.NORMAL); self.btn_run_single_overlay.config(state=tk.NORMAL)
            if hasattr(self, "btn_run_ad"): self.btn_run_ad.config(state=tk.NORMAL)
            if hasattr(self, "btn_run_desc"): self.btn_run_desc.config(state=tk.NORMAL)
            if hasattr(self, "btn_run_chat_json"): self.btn_run_chat_json.config(state=tk.NORMAL)
            if hasattr(self, "btn_plan_cutter"): self.btn_plan_cutter.config(state=tk.NORMAL)
            if hasattr(self, "btn_detect_maps"): self.btn_detect_maps.config(state=tk.NORMAL)
            if hasattr(self, "btn_stop"): self.btn_stop.config(state=tk.DISABLED)
            self.btn_run_clips.config(state=tk.NORMAL); self.btn_run_shorts.config(state=tk.NORMAL)
            self.set_progress(0.0, "Готов к работе", None)
            self._set_keep_awake(False)

    def set_progress(self, pct=None, stage=None, eta_sec=None):
        """Потокобезопасное обновление прогрессбара 0..100%, этапа и ETA (без нагрузки на GUI-поток)."""
        with self._progress_lock:
            self._pending_progress = (pct, stage, eta_sec)

    def _ui_pump(self):
        """Батч-обновление консоли и прогрессбара раз в 80 мс (вместо сотен root.after в секунду)."""
        if not getattr(self, "_ui_alive", True):
            return
        try:
            chunks = []
            while len(chunks) < 80:
                try:
                    chunks.append(self._log_queue.get_nowait())
                except queue.Empty:
                    break
            if chunks:
                self.log_text.insert(tk.END, "".join(chunks))
                # Ограничиваем виджет 1500 строками, чтобы Tk не тормозил на длинных рендерах
                try:
                    n_lines = int(self.log_text.index("end-1c").split(".")[0])
                    if n_lines > 1600:
                        self.log_text.delete("1.0", f"{n_lines - 1400}.0")
                except Exception:
                    pass
                self.log_text.see(tk.END)

            prog = None
            with self._progress_lock:
                if self._pending_progress is not None:
                    prog = self._pending_progress
                    self._pending_progress = None
            if prog is not None:
                pct, stage, eta_sec = prog
                if pct is not None:
                    self.progress_var.set(max(0.0, min(100.0, float(pct))))
                if stage is not None and hasattr(self, "status_lbl"):
                    self.status_lbl.config(text=stage)
                if hasattr(self, "eta_lbl"):
                    if eta_sec is not None and eta_sec > 0.5:
                        em, es = int(eta_sec // 60), int(eta_sec % 60)
                        self.eta_lbl.config(text=f"осталось ~{em}м {es:02d}с" if em else f"осталось ~{es}с")
                    elif pct is not None and pct > 0:
                        self.eta_lbl.config(text=f"{pct:.0f}%")
                    else:
                        self.eta_lbl.config(text="")
        except tk.TclError:
            return
        try:
            self.root.after(80, self._ui_pump)
        except tk.TclError:
            pass

    def _set_keep_awake(self, enable):
        """Запрещает Windows уходить в сон, пока идёт рендер (экран при этом может гаснуть)."""
        if os.name != "nt":
            return
        try:
            import ctypes
            ES_CONTINUOUS = 0x80000000
            ES_SYSTEM_REQUIRED = 0x00000001
            if enable and getattr(self, "keep_awake_var", None) and self.keep_awake_var.get():
                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
                self.log("[СИСТЕМА] Сон Windows заблокирован на время рендера.")
            else:
                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        except Exception:
            pass

    def log(self, message):
        timestamp = time.strftime("[%H:%M:%S] ")
        line = timestamp + message + "\n"
        fh = getattr(self, "_log_fh", None)
        if fh is not None:
            try:
                fh.write(line)
                fh.flush()
            except Exception:
                pass
        if hasattr(self, "_log_queue"):
            self._log_queue.put(line)
        else:
            try:
                self.root.after(0, self._append_log, line)
            except Exception:
                pass

    def _append_log(self, text):
        self.log_text.insert(tk.END, text); self.log_text.see(tk.END)


if __name__ == "__main__":
    root = tk.Tk()
    app = UnifiedDotaStudioApp(root)
    root.mainloop()