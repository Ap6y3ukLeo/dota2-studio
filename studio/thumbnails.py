"""Авто-поиск эмоциональных кадров вебки и вырезка фона PNG для превью (YuNet + EmotiEffLib + BiRefNet-lite ONNX)."""
import os
import threading
import time
import urllib.request
from typing import Callable, Optional

import numpy as np

from . import config as _cfg
from .config import CV2_AVAILABLE, PIL_AVAILABLE, format_time_hms
from .ffmpeg_ops import (
    CancelledError,
    _SUBPROC_FLAGS,
    _run_tracked_bytes,
    check_cancelled,
    extract_frame_pil_fast,
    find_ffmpeg,
    media_duration,
)

if CV2_AVAILABLE:
    import cv2
if PIL_AVAILABLE:
    from PIL import Image, ImageDraw, ImageFont

THUMB_MODEL_DIR = os.path.join(_cfg.ROOT_DIR, "cache", "thumbnails")

_MODELS = {
    "yunet": (
        "face_detection_yunet_2023mar.onnx",
        [
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
        100_000,
    ),
    "emotion": (
        "enet_b0_8_best_afew.onnx",
        [
            "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx",
            "https://raw.githubusercontent.com/av-savchenko/face-emotion-recognition/main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx",
        ],
        5_000_000,
    ),
    "birefnet": (
        "birefnet_lite_fp16.onnx",
        [
            "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model_fp16.onnx",
        ],
        50_000_000,
    ),
    "silueta": (
        "silueta.onnx",
        [
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/silueta.onnx",
        ],
        20_000_000,
    ),
}

# AffectNet-8 (алфавитный порядок enet_b0_8_best_afew.onnx): (русская метка, вес для кликабельного превью)
_EMOTION_META = {
    0: ("Тильт", 1.25),      # Anger
    1: ("Ухмылка", 0.85),    # Contempt
    2: ("Кринж", 1.05),      # Disgust
    3: ("Ужас", 1.15),       # Fear
    4: ("Угар", 1.22),       # Happiness
    5: ("Спокойный", 0.12),  # Neutral
    6: ("Грусть", 0.65),     # Sadness
    7: ("Шок", 1.32),        # Surprise
}


def thumbnail_ai_available() -> bool:
    """True, если доступны OpenCV FaceDetectorYN и onnxruntime."""
    if not CV2_AVAILABLE or not PIL_AVAILABLE:
        return False
    if not hasattr(cv2, "FaceDetectorYN"):
        return False
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def thumbnail_models_status() -> dict[str, bool]:
    out = {}
    for k, (fname, _urls, min_sz) in _MODELS.items():
        p = os.path.join(THUMB_MODEL_DIR, fname)
        out[k] = os.path.exists(p) and os.path.getsize(p) >= min_sz
    return out


def _ensure_model(key: str, log: Optional[Callable[[str], None]] = None) -> str:
    fname, urls, min_sz = _MODELS[key]
    os.makedirs(THUMB_MODEL_DIR, exist_ok=True)
    dst = os.path.join(THUMB_MODEL_DIR, fname)
    if os.path.exists(dst) and os.path.getsize(dst) >= min_sz:
        return dst
    last_err = None
    for url in urls:
        try:
            if log:
                log(f"[ПРЕВЬЮ/AI] Скачиваю модель {fname}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Dota2Studio/1.0"})
            tmp = dst + ".dl.tmp"
            with urllib.request.urlopen(req, timeout=240) as resp:
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        check_cancelled()
                        f.write(chunk)
            if os.path.getsize(tmp) < min_sz:
                os.remove(tmp)
                raise RuntimeError(f"Файл {fname} слишком мал (возможно LFS-заглушка)")
            os.replace(tmp, dst)
            if log:
                log(f"[ПРЕВЬЮ/AI] Загружено: {fname} ({os.path.getsize(dst) / 1048576:.1f} МБ)")
            return dst
        except CancelledError:
            raise
        except Exception as e:
            last_err = e
            if log:
                log(f"[ПРЕВЬЮ/AI] Не удалось скачать {fname} с {url}: {e}")
    raise RuntimeError(f"Не удалось загрузить модель {fname}: {last_err}")


_SESSIONS_LOCK = threading.Lock()
_EMOTION_SESS = None
_BG_SESS = None
_BG_MODEL_KIND = None


def _make_ort_session(model_path: str, threads: int = 4):
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def _get_emotion_session(log=None):
    global _EMOTION_SESS
    if _EMOTION_SESS is None:
        with _SESSIONS_LOCK:
            if _EMOTION_SESS is None:
                p = _ensure_model("emotion", log=log)
                _EMOTION_SESS = _make_ort_session(p, threads=4)
    return _EMOTION_SESS


def _get_bg_session(log=None):
    """Загружает BiRefNet-lite FP16 (при отказе — лёгкий резерв Silueta ONNX)."""
    global _BG_SESS, _BG_MODEL_KIND
    if _BG_SESS is None:
        with _SESSIONS_LOCK:
            if _BG_SESS is None:
                try:
                    p = _ensure_model("birefnet", log=log)
                    _BG_SESS = _make_ort_session(p, threads=4)
                    _BG_MODEL_KIND = "birefnet"
                except CancelledError:
                    raise
                except Exception as e:
                    if log:
                        log(f"[ПРЕВЬЮ/AI] BiRefNet-lite недоступен ({e}), пробую резерв Silueta (42 МБ)...")
                    p = _ensure_model("silueta", log=log)
                    _BG_SESS = _make_ort_session(p, threads=4)
                    _BG_MODEL_KIND = "silueta"
    return _BG_SESS, _BG_MODEL_KIND


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.maximum(e.sum(), 1e-9)


def score_webcam_frame_emotion(bgr_frame: np.ndarray, detector, emo_sess) -> Optional[dict]:
    """Ищет лицо на кадре вебки через YuNet и оценивает яркость эмоции через EmotiEffLib ONNX."""
    if bgr_frame is None or bgr_frame.size == 0:
        return None
    h, w = bgr_frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr_frame)
    if faces is None or len(faces) == 0:
        return None

    # Берём самое крупное уверенное лицо
    best_face = max(faces, key=lambda f: float(f[2] * f[3]) * float(f[-1]))
    fx, fy, fw, fh = [float(v) for v in best_face[:4]]
    conf = float(best_face[-1])
    if conf < 0.65 or fw < 24 or fh < 24:
        return None

    # Кроп лица с небольшим запасом 12% для EmotiEffLib (224x224)
    pad_x, pad_y = fw * 0.12, fh * 0.12
    x0 = max(0, int(fx - pad_x))
    y0 = max(0, int(fy - pad_y))
    x1 = min(w, int(fx + fw + pad_x))
    y1 = min(h, int(fy + fh + pad_y))
    face_bgr = bgr_frame[y0:y1, x0:x1]
    if face_bgr.size == 0:
        return None

    # Резкость лица (отсеиваем смаз при резком повороте головы)
    gray_f = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray_f, cv2.CV_64F).var())
    if sharpness < 18.0:
        return None

    rgb = cv2.cvtColor(cv2.resize(face_bgr, (224, 224), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    inp = rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = np.transpose((inp - mean) / std, (2, 0, 1))[None, :, :, :]

    in_name = emo_sess.get_inputs()[0].name
    logits = emo_sess.run(None, {in_name: inp})[0][0]
    probs = _softmax(np.asarray(logits, dtype=np.float32))

    # Ищем самую сильную НЕ-нейтральную эмоцию
    p_neutral = float(probs[5]) if len(probs) > 5 else 0.0
    non_neutral_idx = [i for i in range(len(probs)) if i != 5]
    top_idx = max(non_neutral_idx, key=lambda i: float(probs[i]) * _EMOTION_META.get(i, ("Эмоция", 1.0))[1])
    emo_label, emo_weight = _EMOTION_META.get(top_idx, ("Эмоция", 1.0))
    emo_prob = float(probs[top_idx])

    # Итоговый рейтинг: выразительность * вес эмоции * анти-нейтральность * бонус за чёткость/размер лица
    sharp_factor = min(1.15, 0.70 + min(sharpness, 220.0) / 480.0)
    size_factor = min(1.10, 0.80 + (fw * fh) / max(1.0, float(w * h) * 0.20))
    score = (1.0 - p_neutral) * (0.45 + emo_prob) * emo_weight * conf * sharp_factor * size_factor

    return {
        "score": float(score),
        "emotion": emo_label,
        "emotion_idx": int(top_idx),
        "emo_prob": emo_prob,
        "non_neutral": 1.0 - p_neutral,
        "sharpness": sharpness,
        "face_box": (x0, y0, x1 - x0, y1 - y0),
    }


def cutout_person_rgba(pil_img, log=None):
    """Вырезает фон с кадра вебки через BiRefNet-lite ONNX (или резерв Silueta) -> прозрачный PIL RGBA."""
    sess, kind = _get_bg_session(log=log)
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    shape = in_meta.shape
    target_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else (1024 if kind == "birefnet" else 320)
    target_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else target_h
    want_fp16 = "float16" in str(in_meta.type).lower()

    rgb = pil_img.convert("RGB")
    orig_w, orig_h = rgb.size
    resized = rgb.resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = np.transpose((arr - mean) / std, (2, 0, 1))[None, :, :, :]
    if want_fp16:
        inp = inp.astype(np.float16)

    out = sess.run(None, {in_name: inp})[-1]
    mask = np.squeeze(np.asarray(out, dtype=np.float32))
    if mask.ndim == 3:
        mask = mask[0]
    # BiRefNet выдаёт логиты -> sigmoid; Silueta уже 0..1 (или логиты если есть отрицательные)
    if float(mask.min()) < -0.05 or float(mask.max()) > 1.05:
        mask = 1.0 / (1.0 + np.exp(-np.clip(mask, -30.0, 30.0)))
    else:
        lo, hi = float(mask.min()), float(mask.max())
        if hi - lo > 1e-4:
            mask = (mask - lo) / (hi - lo)

    alpha_small = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    alpha_img = Image.fromarray(alpha_small, mode="L").resize((orig_w, orig_h), Image.Resampling.LANCZOS)
    # Лёгкая чистка полупрозрачного ореола по краям (мягкий контраст альфы)
    a_np = np.asarray(alpha_img, dtype=np.float32)
    a_np = np.clip((a_np - 18.0) * (255.0 / 222.0), 0.0, 255.0).astype(np.uint8)

    rgba = rgb.convert("RGBA")
    rgba.putalpha(Image.fromarray(a_np, mode="L"))
    return rgba


def _save_contact_sheet(items: list[dict], out_path: str) -> None:
    """Собирает наглядную плитку всех найденных кадров превью на тёмной шахматке."""
    if not items or not PIL_AVAILABLE:
        return
    cols = min(len(items), 3)
    rows = (len(items) + cols - 1) // cols
    tw, th = 420, 340
    pad = 16
    cap_h = 34
    canvas = Image.new("RGBA", (cols * (tw + pad) + pad, rows * (th + cap_h + pad) + pad), (18, 22, 30, 255))
    dr = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 17)
    except Exception:
        font = ImageFont.load_default()

    for idx, it in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + cap_h + pad)
        # Шахматка для показа прозрачности
        cell = 16
        for yy in range(y0, y0 + th, cell):
            for xx in range(x0, x0 + tw, cell):
                col = (44, 50, 62, 255) if (((xx - x0) // cell + (yy - y0) // cell) % 2 == 0) else (32, 37, 47, 255)
                dr.rectangle([xx, yy, min(x0 + tw - 1, xx + cell - 1), min(y0 + th - 1, yy + cell - 1)], fill=col)

        img = it["preview_rgba"].copy()
        img.thumbnail((tw - 10, th - 10), Image.Resampling.LANCZOS)
        ix = x0 + (tw - img.width) // 2
        iy = y0 + (th - img.height) // 2
        canvas.alpha_composite(img, (ix, iy))
        label = f"#{idx + 1} · {it['emotion']} · {format_time_hms(it['time_sec'])}"
        dr.text((x0 + 8, y0 + th + 7), label, fill=(235, 240, 248, 255), font=font)

    canvas.convert("RGB").save(out_path, "PNG")


def extract_thumbnail_candidates(
    video_path: str,
    cam_box: tuple[int, int, int, int],
    out_dir: str,
    ffmpeg_bin: Optional[str] = None,
    top_k: int = 5,
    cutout_bg: bool = True,
    min_gap_sec: float = 30.0,
    log: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> list[dict]:
    """Сканирует вебку видео, находит top_k самых эмоциональных кадров и вырезает фон в прозрачный PNG."""
    if not thumbnail_ai_available():
        raise RuntimeError("Для поиска превью нужны OpenCV (FaceDetectorYN) и onnxruntime.")
    if not video_path or not os.path.exists(video_path):
        raise RuntimeError("Исходное видео не найдено.")

    ff = ffmpeg_bin or find_ffmpeg()
    cx, cy, cw, ch = [int(v) for v in cam_box]
    if cw < 40 or ch < 40:
        raise RuntimeError("Слишком маленькая область вебки — выделите вебку на кадре.")

    dur = media_duration(video_path, ff) or 0.0
    if dur < 2.0:
        raise RuntimeError("Не удалось определить длительность видео.")

    # Адаптивный шаг: ~450-600 кадров на всё видео (для 1ч = 6с, для 3ч = 18с, для 15м = 2с)
    step_sec = max(1.5, min(18.0, dur / 500.0))
    if progress_cb:
        progress_cb(5.0, "Превью: подготовка моделей YuNet + EmotiEffLib...")
    yunet_path = _ensure_model("yunet", log=log)
    emo_sess = _get_emotion_session(log=log)
    # OpenCV на Windows не читает пути с кириллицей через C++ fopen -> грузим буфер в память
    with open(yunet_path, "rb") as _yf:
        _yunet_buf = _yf.read()
    try:
        detector = cv2.FaceDetectorYN.create("onnx", _yunet_buf, b"", (320, 240), 0.65, 0.3, 10)
    except Exception:
        import shutil
        ascii_copy = os.path.join(_cfg.TEMP_DIR, "yunet_2023mar.onnx")
        if not os.path.exists(ascii_copy):
            shutil.copyfile(yunet_path, ascii_copy)
        detector = cv2.FaceDetectorYN.create(ascii_copy, "", (320, 240), 0.65, 0.3, 10)

    # Быстрый кроп области вебки: для длинных видео — параллельный ffmpeg -ss по ключевым кадрам
    # (~15-20с на 3ч VOD вместо линейного чтения 15 ГБ), для коротких — один проход FFmpeg
    sw = min(384, max(160, cw & ~1))
    sh = max(120, int(round(sw * ch / float(cw))) & ~1)
    if log:
        log(f"[ПРЕВЬЮ/AI] Сканирую вебку ({cw}×{ch} в {cx},{cy}) каждые {step_sec:.1f} с...")
    if progress_cb:
        progress_cb(15.0, "Превью: чтение кадров вебки...")

    frames = None
    frame_times = None
    frame_bytes = sw * sh * 3
    if step_sec >= 3.0 and dur >= 120.0:
        import subprocess
        from concurrent.futures import ThreadPoolExecutor
        sample_t = [float(k * step_sec) for k in range(int(dur / step_sec))]
        vf_one = f"crop={cw}:{ch}:{cx}:{cy},scale={sw}:{sh},format=bgr24"

        def _grab_cam(t_val):
            check_cancelled()
            r = subprocess.run(
                [ff, "-v", "error", "-ss", f"{t_val:.2f}", "-i", video_path, "-frames:v", "1",
                 "-vf", vf_one, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                capture_output=True, creationflags=_SUBPROC_FLAGS,
            )
            b = r.stdout or b""
            if len(b) == frame_bytes:
                return t_val, np.frombuffer(b, dtype=np.uint8).reshape(sh, sw, 3)
            return t_val, None

        buf, ts_ok = [], []
        workers = min(6, max(2, (os.cpu_count() or 4) // 2))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for t_val, arr in pool.map(_grab_cam, sample_t):
                if arr is not None:
                    buf.append(arr)
                    ts_ok.append(t_val)
        if buf:
            frames = np.stack(buf, axis=0)
            frame_times = ts_ok

    if frames is None:
        vf = f"fps=1/{step_sec:.3f},crop={cw}:{ch}:{cx}:{cy},scale={sw}:{sh},format=bgr24"
        cmd = [ff, "-v", "error", "-i", video_path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        raw = _run_tracked_bytes(cmd).stdout or b""
        n_frames = len(raw) // frame_bytes
        if n_frames == 0:
            raise RuntimeError("Не удалось извлечь кадры вебки — проверьте координаты области.")
        frames = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, sh, sw, 3)
        frame_times = [float(i * step_sec) for i in range(n_frames)]

    n_frames = len(frames)
    scored: list[dict] = []
    t0 = time.perf_counter()
    for i in range(n_frames):
        if i % 25 == 0:
            check_cancelled()
            if progress_cb:
                progress_cb(20.0 + 45.0 * (i / max(1, n_frames)), f"Превью: анализ эмоций {i}/{n_frames}...")
        res = score_webcam_frame_emotion(frames[i], detector, emo_sess)
        if res is not None:
            res["time_sec"] = float(frame_times[i])
            scored.append(res)

    if not scored:
        raise RuntimeError("Лицо на указанной области вебки не найдено — проверьте рамку вебки на кадре.")

    if log:
        log(f"[ПРЕВЬЮ/AI] Проверено {n_frames} кадров за {time.perf_counter() - t0:.1f} с (лицо найдено на {len(scored)}).")

    # Отбираем top_k лучших с разнесением по времени (>= min_gap_sec) и бонусом за разнообразие эмоций
    scored.sort(key=lambda x: x["score"], reverse=True)
    picked: list[dict] = []
    seen_emos: set[str] = set()
    gap = min(min_gap_sec, max(4.0, dur / max(2, top_k * 2)))

    # Два прохода: сначала стараемся взять разные яркие эмоции, затем добираем сильнейшие
    for diversify in (True, False):
        for cand in scored:
            if len(picked) >= top_k:
                break
            if any(abs(cand["time_sec"] - p["time_sec"]) < gap for p in picked):
                continue
            if diversify and cand["emotion"] in seen_emos and cand["score"] < scored[0]["score"] * 0.92:
                continue
            picked.append(cand)
            seen_emos.add(cand["emotion"])

    os.makedirs(out_dir, exist_ok=True)
    results: list[dict] = []
    for idx, cand in enumerate(picked, 1):
        check_cancelled()
        t_sec = cand["time_sec"]
        if progress_cb:
            progress_cb(68.0 + 28.0 * ((idx - 1) / max(1, len(picked))), f"Превью: вырезка фона {idx}/{len(picked)} ({cand['emotion']})...")

        full_im = extract_frame_pil_fast(ff, video_path, t_sec)
        if full_im is None:
            continue
        fw, fh = full_im.size
        x0 = max(0, min(fw - 16, cx))
        y0 = max(0, min(fh - 16, cy))
        x1 = min(fw, x0 + cw)
        y1 = min(fh, y0 + ch)
        cam_crop = full_im.crop((x0, y0, x1, y1))
        # Для чёткого превью аккуратно увеличиваем мелкую вебку минимум до 720 px по большей стороне
        if max(cam_crop.size) < 720:
            sc = 720.0 / float(max(cam_crop.size))
            cam_crop = cam_crop.resize((int(cam_crop.width * sc), int(cam_crop.height * sc)), Image.Resampling.LANCZOS)

        t_tag = format_time_hms(t_sec).replace(":", "-")
        raw_path = os.path.join(out_dir, f"{idx:02d}_{cand['emotion']}_{t_tag}_raw.png")
        cam_crop.save(raw_path, "PNG")

        cutout_path = ""
        preview_rgba = cam_crop.convert("RGBA")
        if cutout_bg:
            try:
                rgba = cutout_person_rgba(cam_crop, log=log)
                cutout_path = os.path.join(out_dir, f"{idx:02d}_{cand['emotion']}_{t_tag}_cutout.png")
                rgba.save(cutout_path, "PNG")
                preview_rgba = rgba
            except CancelledError:
                raise
            except Exception as e:
                if log:
                    log(f"[ПРЕВЬЮ/AI] Не удалось вырезать фон для кадра #{idx}: {e}")

        results.append({
            "index": idx,
            "time_sec": t_sec,
            "emotion": cand["emotion"],
            "score": round(cand["score"], 3),
            "raw_path": raw_path,
            "cutout_path": cutout_path,
            "preview_rgba": preview_rgba,
        })
        if log:
            log(f"[ПРЕВЬЮ/AI] #{idx}: {cand['emotion']} ({format_time_hms(t_sec)}) -> {os.path.basename(cutout_path or raw_path)}")

    sheet_path = os.path.join(out_dir, "превью_подборка.png")
    _save_contact_sheet(results, sheet_path)
    if log:
        log(f"[ПРЕВЬЮ/AI] Готово! Сводный лист: {sheet_path}")
    for r in results:
        r.pop("preview_rgba", None)
        r["sheet_path"] = sheet_path
    return results
