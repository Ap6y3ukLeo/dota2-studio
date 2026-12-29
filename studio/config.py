"""Пути, конфиг, DPAPI-шифрование, кэш, константы и утилиты времени."""
import base64
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass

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

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(ROOT_DIR, "studio_config.json")
LOG_DIR = os.path.join(ROOT_DIR, "logs")
EMOTE_CACHE_DIR = os.path.join(ROOT_DIR, "cache", "emotes")
WHISPER_MODEL_NAME = "base"
TRANSCRIPT_CACHE_DIR = os.path.join(ROOT_DIR, "cache", "transcripts")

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

_RAW_ASR = str(_config_value("asr_engine", "tinyasr") or "tinyasr").strip().lower()
ASR_ENGINE = _RAW_ASR if _RAW_ASR in ("tinyasr", "whisper") else "whisper"
SEAMLESS_CENSOR = bool(_config_value("seamless_censor", True))


def get_asr_model_tag():
    """Идентификатор активного движка речи для раздельного кэша расшифровок."""
    if ASR_ENGINE == "tinyasr":
        return "tinyasr-en-ru-uk"
    return WHISPER_MODEL_NAME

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
    script_dir = ROOT_DIR
    candidates = ["ru_curse_words.txt", "swears.txt", "russian_swears.txt", "mat.txt"]
    for fname in candidates:
        path = os.path.join(script_dir, fname)
        if os.path.exists(path):
            return path
    return ""

def find_default_overlay_image():
    script_dir = ROOT_DIR
    target_name = "png-transparent-dota-2-the-international-2016-electronic-sports-video-game-others-game-dragon-video-game.png"
    target_path = os.path.join(script_dir, target_name)
    if os.path.exists(target_path):
        return target_path

    for f in os.listdir(script_dir):
        if f.lower().endswith(".png") and ("dragon" in f.lower() or "dota" in f.lower() or "clean" in f.lower()):
            return os.path.join(script_dir, f)
    return ""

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

def _cache_key(video_path, extra=""):
    """Ключ кэша: путь + размер + mtime + модель/движок ASR. Файл изменился — ключ другой."""
    try:
        st = os.stat(video_path)
        raw = f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}|{get_asr_model_tag()}|{extra}"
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

