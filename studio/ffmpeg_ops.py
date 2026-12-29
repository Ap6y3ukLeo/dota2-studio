"""FFmpeg, Intel QSV/CPU-кодирование, отмена задач, пробы медиа, вставка рекламы и экспорт ТГ-каток."""
import io
import os
import re
import shutil
import subprocess
import threading
import time
import numpy as np

from studio import config as _cfg
from studio.config import (
    CV2_AVAILABLE,
    PIL_AVAILABLE,
    ROOT_DIR,
    format_time_hms,
    format_time_ms,
)
if PIL_AVAILABLE:
    from PIL import Image
if CV2_AVAILABLE:
    import cv2

def find_ffmpeg():
    script_dir = ROOT_DIR
    local_ffmpeg = os.path.join(script_dir, "ffmpeg.exe")
    if os.path.exists(local_ffmpeg):
        return local_ffmpeg
    cwd_ffmpeg = os.path.join(os.getcwd(), "ffmpeg.exe")
    if os.path.exists(cwd_ffmpeg):
        return cwd_ffmpeg
    return shutil.which("ffmpeg") or "ffmpeg"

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
    if not _cfg._config_value("use_gpu_qsv", True):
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
            tmp = os.path.join(_cfg.TEMP_DIR, f"ad_probe_{int(time.time()*1000)}.png")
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

def measure_audio_rms(path, ffmpeg_bin, max_sec=120):
    """Средняя громкость (RMS) активных секунд аудиодорожки файла (для выравнивания интро и рекламы)."""
    if not path or not os.path.exists(path):
        return None
    tmp = os.path.join(_cfg.TEMP_DIR, f"rms_{int(time.time()*1000)}_{os.getpid()}.wav")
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
    err_log_path = os.path.join(_cfg.TEMP_DIR, f"ffmpeg_stderr_{os.getpid()}_{int(time.time()*1000)}.log")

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

def _ff_path(p):
    """Путь для фильтра ffmpeg: прямые слэши и экранированное двоеточие диска."""
    return "'" + os.path.abspath(p).replace("\\", "/").replace(":", r"\:") + "'"

