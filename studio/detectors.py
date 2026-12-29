"""CV-детекторы Dota 2 (килы v4 CV+RapidOCR, хвост боя, параллельный анализ карт, автокарты OCR, баннер, чат-хайп)."""
import json
import os
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.signal import find_peaks

from studio import config as _cfg
from studio.config import (
    CV2_AVAILABLE,
    _cache_key,
    _cache_load,
    _cache_save,
)
if CV2_AVAILABLE:
    import cv2
from studio.ffmpeg_ops import (
    CancelledError,
    _SUBPROC_FLAGS,
    _run_tracked_bytes,
    check_cancelled,
    find_ffmpeg,
    imread_unicode,
    imwrite_unicode,
    media_duration,
)

_RAPID_OCR = None
_RAPID_OCR_TRIED = False
_RAPID_OCR_LOCK = threading.Lock()


def rapidocr_available():
    """True, если rapidocr_onnxruntime доступен для чтения счёта и таймера Dota 2."""
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def get_rapid_ocr():
    """Лениво загружает RapidOCR (только распознавание текста без детектора, ONNX CPU)."""
    global _RAPID_OCR, _RAPID_OCR_TRIED
    if _RAPID_OCR is not None:
        return _RAPID_OCR
    if _RAPID_OCR_TRIED:
        return None
    with _RAPID_OCR_LOCK:
        if _RAPID_OCR is None and not _RAPID_OCR_TRIED:
            _RAPID_OCR_TRIED = True
            try:
                from rapidocr_onnxruntime import RapidOCR
                try:
                    _RAPID_OCR = RapidOCR(use_text_det=False, use_angle_cls=False)
                except TypeError:
                    _RAPID_OCR = RapidOCR()
            except Exception:
                _RAPID_OCR = None
    return _RAPID_OCR


def _ocr_prep_gray(gray_2d: np.ndarray) -> np.ndarray:
    """Готовит мелкий HUD-кроп (счёт/часы) для RapidOCR: контраст + 2x апскейл + тёмная рамка."""
    g = gray_2d
    if g.size == 0:
        return np.zeros((32, 64, 3), dtype=np.uint8)
    lo, hi = float(np.percentile(g, 15)), float(np.percentile(g, 99))
    if hi - lo > 12.0:
        g = np.clip((g.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    if CV2_AVAILABLE:
        big = cv2.resize(g, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(big, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=12)
        return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
    big = np.repeat(np.repeat(g, 2, axis=0), 2, axis=1)
    return np.stack([big, big, big], axis=-1)


def _ocr_rec_batch(ocr, gray_list):
    """Пакетно распознаёт список 2D-кропов HUD через RapidOCR CRNN (~3–5 мс на бокс)."""
    if ocr is None or not gray_list:
        return []
    bgr_list = [_ocr_prep_gray(g) for g in gray_list]
    try:
        with _RAPID_OCR_LOCK:
            if hasattr(ocr, "text_recognizer"):
                res, _ = ocr.text_recognizer(bgr_list)
                return [
                    (str(r[0]).strip(), float(r[1])) if (r and len(r) >= 2) else ("", 0.0)
                    for r in res
                ]
            out = []
            for img in bgr_list:
                res, _ = ocr(img)
                if res and len(res[0]) >= 3:
                    out.append((str(res[0][1]).strip(), float(res[0][2])))
                else:
                    out.append(("", 0.0))
            return out
    except Exception:
        return [("", 0.0)] * len(gray_list)


def _parse_score_text(raw: str, conf: float):
    """Парсит распознанное число счёта (0..199), включая полноширинные CJK-цифры RapidOCR."""
    if not raw or conf < 0.22:
        return None
    norm = unicodedata.normalize("NFKC", str(raw)).strip()
    cleaned = norm.translate(str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8"}))
    if re.search(r"[A-Za-zА-Яа-яёЁ]", cleaned):
        return None
    digits = re.sub(r"[^0-9]", "", cleaned)
    if not digits or len(digits) > 3:
        return None
    val = int(digits)
    return val if 0 <= val <= 199 else None


def _parse_clock_text(raw: str, conf: float):
    """Парсит игровой таймер Dota 2 ('18:37', '0:51', '30155'->30:55, '1:05:12') -> секунды матча."""
    if not raw or conf < 0.45:
        return None
    norm = unicodedata.normalize("NFKC", str(raw)).strip()
    cleaned = norm.translate(str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", ";": ":", ".": ":"}))
    if re.search(r"[A-Za-zА-Яа-яёЁ]", cleaned):
        return None
    m = re.search(r"(\d{1,2})\s*:\s*(\d{2})(?:\s*:\s*(\d{2}))?", cleaned)
    if m:
        if m.group(3) is not None:
            hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if hh <= 3 and mm < 60 and ss < 60:
                return hh * 3600 + mm * 60 + ss
        else:
            mm, ss = int(m.group(1)), int(m.group(2))
            if mm <= 180 and ss < 60:
                return mm * 60 + ss
    digits = re.sub(r"[^0-9]", "", cleaned)
    if len(digits) in (3, 4) and conf >= 0.55:
        mm, ss = int(digits[:-2]), int(digits[-2:])
        if mm <= 120 and ss < 60:
            return mm * 60 + ss
    # Двоеточие на мелком шрифте иногда распознаётся как '1' ('30155' -> 30:55)
    if len(digits) == 5 and digits[2] == "1" and conf >= 0.55:
        mm, ss = int(digits[:2]), int(digits[3:])
        if mm <= 120 and ss < 60:
            return mm * 60 + ss
    return None


def _ocr_read_score_int(ocr, gray_2d: np.ndarray):
    """Читает число счёта (0..199) в узком боксе HUD. При сомнениях возвращает None."""
    pairs = _ocr_rec_batch(ocr, [gray_2d])
    return _parse_score_text(*pairs[0]) if pairs else None


def _ocr_read_clock_sec(ocr, gray_2d: np.ndarray):
    """Читает игровой таймер Dota 2 ('18:37', '0:51', '1:05:12') -> секунды матча или None."""
    pairs = _ocr_rec_batch(ocr, [gray_2d])
    return _parse_clock_text(*pairs[0]) if pairs else None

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
    """Гибридный детектор v4: быстрый пошаговый CV (4 fps) + верификация цифр счёта через RapidOCR (ONNX CPU).
    Кэшируется на диске: повторный прогон «План -> Финал» проходит мгновенно."""
    use_ocr = rapidocr_available()
    key = _cache_key(video_path, f"kills_v4c|ocr={int(use_ocr)}|{float(start_sec):.1f}|{float(end_sec):.1f}")
    cached = _cache_load(key)
    if cached and "kill_times" in cached and "vis_1s" in cached:
        return [float(t) for t in cached["kill_times"]], np.array(cached["vis_1s"], dtype=np.float32)

    fps = 4
    # Боксы счёта (42x22 для чёткого OCR; для пиксельного шага уменьшаем до 30x16)
    OBW, OBH = 42, 22
    BW, BH = 30, 16
    MH = 34
    FW = OBW * 2
    FH = OBH + MH
    boxes = ((0.4525, 0.0090), (0.5295, 0.0090))
    # fps=4 ставим ДО split/crop/scale — FFmpeg не обрабатывает лишние 56 кадров/с
    fc = (
        f"[0:v]fps={fps},split=3[s0][s1][s2];"
        f"[s0]crop=iw*0.020:ih*0.020:iw*{boxes[0][0]}:ih*{boxes[0][1]},scale={OBW}:{OBH},format=gray[b0];"
        f"[s1]crop=iw*0.020:ih*0.020:iw*{boxes[1][0]}:ih*{boxes[1][1]},scale={OBW}:{OBH},format=gray[b1];"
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
    top_hi = frames[:, :OBH, :]
    mid = frames[:, OBH:, :].astype(np.int16)

    # Посекундная визуальная активность центра экрана (вспышки спеллов / движение камеры в файте)
    mid_diff = np.abs(np.diff(mid, axis=0)).mean(axis=(1, 2))
    dur_sec = max(1, int(end_sec - start_sec))
    vis_1s = np.zeros(dur_sec, dtype=np.float32)
    for sec_i in range(dur_sec):
        a = sec_i * fps
        b = min(len(mid_diff), a + fps)
        if b > a:
            vis_1s[sec_i] = float(mid_diff[a:b].mean())

    # Внутренний плотный кроп цифр (30x16) для откалиброванного пошагового детектора без дрейфа
    y0_in, x0_in = (OBH - BH) // 2, (OBW - BW) // 2
    b0_u8 = top_hi[:, y0_in : y0_in + BH, x0_in : x0_in + BW]
    b1_u8 = top_hi[:, y0_in : y0_in + BH, OBW + x0_in : OBW + x0_in + BW]
    b0 = (b0_u8 > 200).astype(np.int16)
    b1 = (b1_u8 > 200).astype(np.int16)
    d0 = np.abs(np.diff(b0, axis=0)).sum(axis=(1, 2))
    d1 = np.abs(np.diff(b1, axis=0)).sum(axis=(1, 2))
    pix0 = b0.sum(axis=(1, 2))
    pix1 = b1.sum(axis=(1, 2))
    dark0 = b0_u8.mean(axis=(1, 2)) < 140
    dark1 = b1_u8.mean(axis=(1, 2)) < 140
    in_game = (pix0 >= 4) & (pix0 <= 230) & (pix1 >= 4) & (pix1 <= 230) & dark0 & dark1

    candidates = []  # (frame_idx, box_idx, t)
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
                    candidates.append((i, bi, t))
                    last_kill_box_t[bi] = t
            elif d_arr[i - 1] <= 4 and d_arr[i] >= 6 and d_arr[i + 2] <= 4:
                if int(np.abs(b_arr[i + 2] - b_arr[i - 1]).sum()) >= 14:
                    candidates.append((i, bi, t))
                    last_kill_box_t[bi] = t

    # Пакетная верификация кандидатов через RapidOCR CRNN (~0.4 с на всю карту!)
    ocr = get_rapid_ocr() if use_ocr else None
    kill_times = []
    kills_by_side = [[], []]
    ocr_verified = 0
    ocr_rejected = 0
    ocr_rescued = 0
    last_known_score = [None, None]

    ocr_pairs = []
    if ocr is not None and candidates:
        crops = []
        for (fi, bi, _t) in candidates:
            x_off = 0 if bi == 0 else OBW
            crops.append(top_hi[max(0, fi - 2), :, x_off : x_off + OBW])
            crops.append(top_hi[min(n - 1, fi + 2), :, x_off : x_off + OBW])
        ocr_pairs = _ocr_rec_batch(ocr, crops)

    for idx_c, (fi, bi, t) in enumerate(candidates):
        if ocr is None or len(ocr_pairs) < (idx_c + 1) * 2:
            kill_times.append(t)
            kills_by_side[bi].append(t)
            continue
        v_before = _parse_score_text(*ocr_pairs[idx_c * 2])
        v_after = _parse_score_text(*ocr_pairs[idx_c * 2 + 1])

        if v_before is not None and v_after is not None:
            delta = v_after - v_before
            if 1 <= delta <= 4:
                for k_i in range(delta):
                    kt = t + k_i * 0.1
                    kill_times.append(kt)
                    kills_by_side[bi].append(kt)
                last_known_score[bi] = v_after
                ocr_verified += delta
            else:
                ocr_rejected += 1
        elif v_after is not None and last_known_score[bi] is not None:
            delta = v_after - last_known_score[bi]
            if 1 <= delta <= 4:
                for k_i in range(delta):
                    kt = t + k_i * 0.1
                    kill_times.append(kt)
                    kills_by_side[bi].append(kt)
                last_known_score[bi] = v_after
                ocr_verified += delta
            elif delta == 0:
                ocr_rejected += 1
            else:
                kill_times.append(t)
                kills_by_side[bi].append(t)
        else:
            kill_times.append(t)
            kills_by_side[bi].append(t)

    # Контрольный OCR-свип каждые 5 с: находит килы, которые пиксельный детектор мог пропустить
    # (например, узкий переход 10->11 или 26->27), и бинарным поиском находит точную секунду!
    if ocr is not None and n >= fps * 10:
        sweep_step = fps * 5
        sweep_idx = list(range(2, n - 2, sweep_step))
        if not sweep_idx or (n - 3) - sweep_idx[-1] >= fps * 2:
            sweep_idx.append(n - 3)
        dark_idx = [
            i for i in sweep_idx
            if float(top_hi[i, :, :OBW].mean()) < 145.0 and float(top_hi[i, :, OBW:].mean()) < 145.0
        ]
        if len(dark_idx) >= 2:
            sweep_crops = []
            for i in dark_idx:
                sweep_crops.append(top_hi[i, :, :OBW])
                sweep_crops.append(top_hi[i, :, OBW : OBW * 2])
            sweep_res = _ocr_rec_batch(ocr, sweep_crops)
            for bi in (0, 1):
                x_off = 0 if bi == 0 else OBW
                readings = []
                for k, fi in enumerate(dark_idx):
                    val = _parse_score_text(*sweep_res[k * 2 + bi])
                    if val is not None:
                        readings.append((fi, val))
                if len(readings) < 2:
                    continue
                # Строим монотонно подтверждённую траекторию счёта (отсекая одиночные OCR-выбросы)
                confirmed = []
                for idx_r, (fi, val) in enumerate(readings):
                    if not confirmed:
                        # Стартовую точку принимаем, если рядом в пределах 3 замеров есть согласованная
                        ok_seed = any(
                            0 <= (readings[j][1] - val) <= 6
                            for j in range(idx_r + 1, min(len(readings), idx_r + 4))
                        )
                        if ok_seed:
                            confirmed.append((fi, val))
                        continue
                    prev_fi, prev_val = confirmed[-1]
                    dv = val - prev_val
                    if dv == 0:
                        confirmed.append((fi, val))
                    elif 1 <= dv <= 6:
                        # Подтверждаем рост: либо следующий замер >= val, либо через 1 с счёт такой же
                        if idx_r + 1 < len(readings):
                            ok_up = any(
                                val <= readings[j][1] <= val + 6
                                for j in range(idx_r + 1, min(len(readings), idx_r + 3))
                            )
                        else:
                            v_chk = _ocr_read_score_int(ocr, top_hi[min(n - 1, fi + 2), :, x_off : x_off + OBW])
                            ok_up = (v_chk is not None and v_chk >= val)
                        if ok_up:
                            confirmed.append((fi, val))
                if confirmed:
                    last_known_score[bi] = max(last_known_score[bi] or 0, confirmed[-1][1])
                # Для каждого подтверждённого прироста проверяем, не пропустил ли его CV
                for (fi_a, va), (fi_b, vb) in zip(confirmed, confirmed[1:]):
                    delta = vb - va
                    if delta <= 0:
                        continue
                    ta = start_sec + fi_a / float(fps)
                    tb = start_sec + fi_b / float(fps)
                    already = sum(1 for kt in kills_by_side[bi] if (ta - 2.0) <= kt <= (tb + 2.0))
                    missing = delta - already
                    if missing <= 0:
                        continue
                    # Бинарный поиск точного кадра смены цифры (всего 4–5 вызовов CRNN = ~18 мс!)
                    lo, hi = fi_a, fi_b
                    while hi - lo > 2:
                        mid = (lo + hi) // 2
                        vm = _ocr_read_score_int(ocr, top_hi[mid, :, x_off : x_off + OBW])
                        if vm is not None and vm > va:
                            hi = mid
                        elif vm is not None and vm <= va:
                            lo = mid
                        else:
                            # Кадр смазан — сдвигаемся на 1 кадр вправо
                            lo = min(hi - 1, mid + 1)
                            break
                    t_exact = start_sec + hi / float(fps)
                    for m_i in range(missing):
                        kt = t_exact + m_i * 0.1
                        kill_times.append(kt)
                        kills_by_side[bi].append(kt)
                    ocr_rescued += missing

    if logger and ocr is not None and (ocr_verified or ocr_rejected or ocr_rescued):
        sc_txt = f" (финал ~{last_known_score[0]}:{last_known_score[1]})" if all(x is not None for x in last_known_score) else ""
        rescue_txt = f", доискано OCR: +{ocr_rescued}" if ocr_rescued else ""
        logger(f"[CV+OCR v4] Подтверждено OCR: {ocr_verified}{rescue_txt}, отсеяно ложных: {ocr_rejected}{sc_txt}.")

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

def _sample_dota_hud_fast(video_path, ffmpeg_bin, step_sec, obw, obh, cw):
    """Быстрая параллельная выборка 3 боксов HUD (Radiant, Dire, Clock) каждые step_sec с.
    6 воркеров ffmpeg -ss прыгают сразу по ключевым кадрам (~20 с на 2.5ч VOD вместо 2+ минут)."""
    import subprocess
    ff = ffmpeg_bin or find_ffmpeg()
    fw = obw * 2 + cw
    frame_bytes = fw * obh
    dur = media_duration(video_path, ff) or 0.0
    fc = (
        f"[0:v]split=3[s0][s1][s2];"
        f"[s0]crop=iw*0.020:ih*0.020:iw*0.4525:ih*0.0090,scale={obw}:{obh},format=gray[b0];"
        f"[s1]crop=iw*0.020:ih*0.020:iw*0.5295:ih*0.0090,scale={obw}:{obh},format=gray[b1];"
        f"[s2]crop=iw*0.032:ih*0.021:iw*0.484:ih*0.017,scale={cw}:{obh},format=gray[clk];"
        f"[b0][b1][clk]hstack=inputs=3,format=gray[out]"
    )
    if dur >= max(60.0, step_sec * 10.0):
        times = list(range(0, int(dur), int(step_sec)))
        out = np.zeros((len(times), obh, fw), dtype=np.uint8)

        def _grab_one(idx_ts):
            idx, ts = idx_ts
            check_cancelled()
            r = subprocess.run(
                [ff, "-v", "error", "-ss", str(ts), "-i", video_path, "-frames:v", "1",
                 "-filter_complex", fc, "-map", "[out]", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                capture_output=True, creationflags=_SUBPROC_FLAGS,
            )
            b = r.stdout or b""
            if len(b) == frame_bytes:
                return idx, np.frombuffer(b, dtype=np.uint8).reshape(obh, fw)
            return idx, None

        ok_cnt = 0
        workers = min(6, max(2, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, arr in pool.map(_grab_one, enumerate(times)):
                if arr is not None:
                    out[idx] = arr
                    ok_cnt += 1
        if ok_cnt >= 10:
            return out

    # Запасной потоковый вариант для коротких или нестандартных файлов
    fc_seq = f"[0:v]fps=1/{int(step_sec)},split=3[s0][s1][s2];" + fc.split(";", 1)[1]
    cmd = [ff, "-v", "error", "-i", video_path, "-filter_complex", fc_seq,
           "-map", "[out]", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = _run_tracked_bytes(cmd).stdout or b""
    n = len(raw) // frame_bytes
    if n < 10:
        return None
    return np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, obh, fw)


def detect_dota_maps(video_path, ffmpeg_bin=None, logger=None, step_sec=30, min_map_sec=720):
    """Автопоиск границ карт Dota 2 в VOD по панели счёта + чтению игрового таймера через RapidOCR.
    Точно разделяет соседние карты при сбросе часов матча и отсекает лобби/реакции.
    Возвращает до 5 кортежей (start_sec, end_sec) с запасом 2 мин на драфт."""
    if not video_path or not os.path.exists(video_path):
        return []
    OBW, OBH = 42, 22
    CW = 64
    BW, BH = 30, 16
    try:
        frames = _sample_dota_hud_fast(video_path, ffmpeg_bin, step_sec, OBW, OBH, CW)
    except CancelledError:
        raise
    except Exception:
        return []
    if frames is None or len(frames) < 10:
        return []
    n = len(frames)
    y0_in, x0_in = (OBH - BH) // 2, (OBW - BW) // 2
    b0_u8 = frames[:, y0_in : y0_in + BH, x0_in : x0_in + BW]
    b1_u8 = frames[:, y0_in : y0_in + BH, OBW + x0_in : OBW + x0_in + BW]
    pix0 = (b0_u8 > 200).sum(axis=(1, 2))
    pix1 = (b1_u8 > 200).sum(axis=(1, 2))
    dark0 = b0_u8.mean(axis=(1, 2)) < 135
    dark1 = b1_u8.mean(axis=(1, 2)) < 135
    in_game = (pix0 >= 4) & (pix0 <= 220) & (pix1 >= 4) & (pix1 <= 220) & dark0 & dark1

    # Пакетно читаем игровой таймер через RapidOCR CRNN (~0.9 с на весь 3ч VOD!)
    ocr = get_rapid_ocr()
    raw_clk = []  # (frame_idx, vod_sec, game_clock_sec)
    if ocr is not None:
        stride = 2 if step_sec <= 15 else 1
        cand_indices = [
            i for i in range(0, n, stride)
            if float(frames[i, :, OBW * 2 : OBW * 2 + CW].mean()) < 165.0
        ]
        check_cancelled()
        if cand_indices:
            clk_crops = [frames[i, :, OBW * 2 : OBW * 2 + CW] for i in cand_indices]
            rec_out = _ocr_rec_batch(ocr, clk_crops)
            for i, (txt, conf) in zip(cand_indices, rec_out):
                g_sec = _parse_clock_text(txt, conf)
                if g_sec is not None:
                    raw_clk.append((i, i * step_sec, g_sec))

    # Отсекаем одиночные OCR-выбросы по согласованности с соседними замерами часов (±3 мин)
    clk_readings = []
    for idx_r, (fi, vt, gt) in enumerate(raw_clk):
        consistent = False
        for j in range(max(0, idx_r - 6), min(len(raw_clk), idx_r + 7)):
            if j == idx_r:
                continue
            _, vt2, gt2 = raw_clk[j]
            dv = abs(vt2 - vt)
            if dv == 0 or dv > 180:
                continue
            dg = (gt2 - gt) if vt2 > vt else (gt - gt2)
            # Часы матча тикают ~1x (или медленнее в паузе, или -60..0 до выхода крипов)
            if -90 <= dg <= dv * 1.25 + 60:
                consistent = True
                break
        if consistent:
            clk_readings.append((fi, vt, gt))

    dur_total = n * step_sec
    if len(clk_readings) >= 6:
        # Группируем по реальному ходу часов матча: разрыв > 5 мин или сброс часов назад >= 180с = новая карта
        groups = [[clk_readings[0]]]
        for item in clk_readings[1:]:
            prev_i, prev_vt, prev_gt = groups[-1][-1]
            cur_i, cur_vt, cur_gt = item
            vod_gap = cur_vt - prev_vt
            recent_g = [x[2] for x in groups[-1][-3:]]
            med_g = float(np.median(recent_g))
            if vod_gap > 300 or (cur_gt + 180 < med_g and cur_gt < 600):
                groups.append([item])
            else:
                expected_gt = prev_gt + vod_gap
                if abs(cur_gt - expected_gt) <= max(vod_gap * 1.6, 240.0) or (cur_gt >= prev_gt - 90 and cur_gt <= expected_gt + 180):
                    groups[-1].append(item)

        maps = []
        for grp in groups:
            if len(grp) < 5:
                continue
            first_vt = grp[0][1]
            last_vt = grp[-1][1]
            span = last_vt - first_vt
            if span < min_map_sec:
                continue
            # Уточняем реальный старт матча по первому значению часов + 2 мин запас на драфт
            first_gt = grp[0][2]
            map_start = max(0.0, first_vt - (min(first_gt, 180) if first_gt < 300 else 0) - 120.0)
            map_end = min(float(dur_total), last_vt + 45.0)
            maps.append((map_start, map_end))
            if logger:
                max_gt = max(x[2] for x in grp)
                s_rad = s_dir = None
                for tail_item in reversed(grp[-3:]):
                    t_fi = tail_item[0]
                    sc_res = _ocr_rec_batch(ocr, [frames[t_fi, :, :OBW], frames[t_fi, :, OBW : OBW * 2]])
                    if len(sc_res) == 2:
                        r_v = _parse_score_text(*sc_res[0])
                        d_v = _parse_score_text(*sc_res[1])
                        if r_v is not None and d_v is not None:
                            s_rad, s_dir = r_v, d_v
                            break
                sc_info = f", финал ~{s_rad}:{s_dir}" if (s_rad is not None and s_dir is not None) else ""
                logger(
                    f"[АВТОКАРТЫ + OCR] Карта {len(maps)}: "
                    f"{int(map_start//3600):02d}:{int((map_start%3600)//60):02d}:{int(map_start%60):02d} — "
                    f"{int(map_end//3600):02d}:{int((map_end%3600)//60):02d}:{int(map_end%60):02d} "
                    f"(матч до {int(max_gt//60)}:{int(max_gt%60):02d}{sc_info})"
                )
        if maps:
            return maps[:5]

    # Откат на классический пиксельный детектор (если OCR недоступен или нестандартный HUD)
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

    maps = []
    for s, e in merged:
        if e - s >= min_map_sec:
            maps.append((max(0.0, s - 120.0), min(float(dur_total), e + 30.0)))
    if logger:
        logger(f"[АВТОКАРТЫ] Найдено карт: {len(maps[:5])}")
    return maps[:5]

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



def detect_maps_kills_parallel(video_path, map_tasks, logger=None, rms_values=None, max_workers=3):
    """Анализирует несколько карт VOD параллельно (каждая карта запускает отдельный ffmpeg 4 fps).
    map_tasks: список (map_num, m_start, m_end_c, chat_hype_curve).
    Возвращает dict {map_num: fights_details}."""
    if not map_tasks:
        return {}
    if len(map_tasks) == 1:
        mn, ms, me, ch = map_tasks[0]
        return {mn: detect_dota_kills(video_path, ms, me, logger=logger,
                                      rms_values=rms_values, chat_hype=ch, return_details=True)}

    workers = min(max_workers, len(map_tasks), max(1, (os.cpu_count() or 2) // 2))
    if logger:
        logger(f"[CV-ДЕТЕКТОР v3] Параллельный анализ {len(map_tasks)} карт в {workers} потоках...")

    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                detect_dota_kills, video_path, ms, me,
                logger, rms_values, ch, True
            ): mn
            for (mn, ms, me, ch) in map_tasks
        }
        for fut in as_completed(futs):
            mn = futs[fut]
            results[mn] = fut.result()
    return results
