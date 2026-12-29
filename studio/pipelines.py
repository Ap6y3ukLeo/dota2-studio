"""UI-независимые пайплайны всех 9 вкладок (используются и Tkinter, и PySide6 Qt6, и CLI)."""
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

from . import config as _cfg
from .config import (
    CV2_AVAILABLE,
    DONATION_TRIGGERS,
    MontageSnapshot,
    PIL_AVAILABLE,
    WHISPER_AVAILABLE,
    WHISPER_MODEL_NAME,
    _check_temp_disk_space,
    format_time_hms,
    format_time_ms,
)
from .ffmpeg_ops import (
    CancelledError,
    _COLOR_ARGS,
    _COLOR_VF,
    _run_tracked,
    _write_concat_list,
    ad_probe,
    check_cancelled,
    export_full_maps_for_telegram,
    ffmpeg_reason,
    ffmpeg_run,
    insert_ad_at,
    match_volume_gain,
    measure_audio_rms,
    media_duration,
    output_to_source_time,
    probe_media,
    run_ffmpeg_with_progress,
    shorts_ad_overlay_filter,
    shorts_ad_splice_filter,
    use_qsv,
    video_enc_args,
    video_has_alpha,
)
from .speech import (
    active_asr_engine,
    adjust_cuts_to_speech,
    asr_available,
    build_speech_boundary_windows,
    detect_speech_intervals_vad,
    find_nearest_silence,
    get_whisper_model,
    is_bad_word,
    load_user_swears,
    transcribe_segments,
    transcribe_speech_intervals,
    transcribe_words_wav,
)
from .voice_censor import (
    get_gtcrn_denoiser,
    remove_voice_in_span,
    seamless_censor_runtime_available,
)
from .thumbnails import extract_thumbnail_candidates
from .detectors import (
    analyze_chat_hype,
    detect_maps_kills_parallel,
    remove_fake_checkerboard_transparency,
)
from .chat_render import render_transparent_chat_video
from .clips import (
    _blur_box_chains,
    build_clips_compilation,
    download_top_twitch_clips_ytdlp,
)
from .ai_texts import (
    deepseek_chat,
    deepseek_find_moments,
    deepseek_pick_shorts,
    generate_cuts_report,
    make_description,
    make_polls,
    make_tg_post,
    make_thumb_prompt,
    shift_chapters_file,
)

if CV2_AVAILABLE:
    import cv2


@dataclass
class PipelineContext:
    """Контекст исполнения пайплайна — абстрагирует UI-колбэки (Tkinter / PySide6 / CLI)."""
    ffmpeg_bin: str
    log: Callable[[str], None] = lambda _msg: None
    progress: Callable[[float, str, Optional[float]], None] = lambda _p, _s="", _e=None: None
    on_info: Callable[[str, str], None] = lambda _t, _m: None
    on_error: Callable[[str, str], None] = lambda _t, _m: None
    on_done: Callable[[], None] = lambda: None
    deepseek_key: str = ""
    vod_audio_cache: dict = field(default_factory=dict)


def deepseek_filter_swears(words, candidates, key, log, limit=1000):
    """Просит DeepSeek отсеять слова, которые только похожи на мат."""
    key = (key or "").strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key or not candidates:
        if candidates and not key:
            log("[ЦЕНЗОР] Ключ DeepSeek не задан — проверяю без контекста.")
        return candidates

    work = candidates[:limit]
    if len(candidates) > limit:
        log(f"[ЦЕНЗОР] Кандидатов больше {limit} — остальные проверю локально.")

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
            answer = deepseek_chat(
                prompt, key, max_tokens=300,
                system="Ты редактор нарезок Dota 2. Оставляешь для цензуры только настоящий мат.",
            )
        except Exception as e:
            log(f"[ЦЕНЗОР] DeepSeek недоступен, оставляю локальную проверку: {e}")
            return candidates

        text = (answer or "").upper()
        found = {int(m.group()) for m in re.finditer(r"\d+", text) if 1 <= int(m.group()) <= len(chunk)}
        if not found and "NONE" not in text:
            keep.update(chunk)
            continue
        for n, idx in enumerate(chunk, 1):
            if n in found:
                keep.add(idx)

    keep.update(candidates[limit:])
    return sorted(keep)


def mute_audio_data(ctx: PipelineContext, video_path, swear_file_path):
    """Заглушает маты в аудиодорожке видео через выбранный движок речи (TinyASR или Whisper) + словарь."""
    if not asr_available():
        ctx.log("[ЦЕНЗОР] Ни TinyASR, ни faster-whisper не установлены. Пропуск цензуры.")
        return None, 0

    swear_dict = load_user_swears(swear_file_path)
    if not swear_dict:
        ctx.log("[ЦЕНЗОР] Словарь матов пуст или не найден.")
        return None, 0

    temp_wav = os.path.join(_cfg.TEMP_DIR, f"censor_in_{os.getpid()}_{int(time.time()*1000)}.wav")
    out_clean_wav = os.path.join(_cfg.TEMP_DIR, f"censor_out_{os.getpid()}_{int(time.time()*1000)}.wav")

    try:
        check_cancelled()
        ctx.log("[ЦЕНЗОР] Экспорт аудиодорожки для анализа речи...")
        cmd = [ctx.ffmpeg_bin, "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", temp_wav]
        res_exp = _run_tracked(cmd)
        if res_exp.returncode != 0:
            raise RuntimeError(f"FFmpeg не смог вытащить аудио: {ffmpeg_reason(res_exp.stderr)}")

        rate, audio_data = wavfile.read(temp_wav)
        total_duration_sec = len(audio_data) / float(rate)

        ctx.log(f"[ЦЕНЗОР] Распознавание речи ({int(total_duration_sec//60)} мин)...")
        words = transcribe_words_wav(temp_wav, log=ctx.log)

        candidates = [i for i, (txt, _, _) in enumerate(words) if is_bad_word(txt, swear_dict)]
        ctx.log(f"[ЦЕНЗОР] Кандидатов на мат: {len(candidates)} из {len(words)} слов.")
        approved = deepseek_filter_swears(words, candidates, ctx.deepseek_key, ctx.log)
        if len(approved) != len(candidates):
            ctx.log(f"[ЦЕНЗОР] DeepSeek отсеял ложные срабатывания: {len(candidates)} -> {len(approved)}.")

        if not audio_data.flags.writeable:
            audio_data = audio_data.copy()
        clean_audio = audio_data
        muted_count = 0
        max_fade_len = int(0.015 * rate)
        use_tinyasr_timing = (active_asr_engine() == "tinyasr")

        denoiser = None
        if getattr(_cfg, "SEAMLESS_CENSOR", True) and approved and seamless_censor_runtime_available():
            try:
                denoiser = get_gtcrn_denoiser(log=ctx.log)
                ctx.log("[ЦЕНЗОР] Режим: бесшовный (GTCRN — глушится только голос, звуки игры остаются).")
            except Exception as e:
                ctx.log(f"[ЦЕНЗОР] Бесшовный GTCRN недоступен ({e}) — использую классический mute.")
                denoiser = None

        for n, idx in enumerate(approved):
            check_cancelled()
            if n and n % 50 == 0:
                pct = min(99.0, (idx / max(1, len(words))) * 100.0)
                ctx.log(f"[ЦЕНЗОР ПРОГРЕСС] {pct:.0f}% | Заглушено: {muted_count}")

            _txt, w_start, w_end = words[idx]
            dur = w_end - w_start
            if dur > 0.75:
                w_start = w_end - 0.60
                dur = 0.60
            elif dur < 0.04:
                mid = (w_start + w_end) * 0.5
                w_start, w_end = max(0.0, mid - 0.08), min(total_duration_sec, mid + 0.08)
                dur = w_end - w_start

            if use_tinyasr_timing:
                # У RNN-T короткие выкрики могут запаздывать на ~100-150 мс — берём запас слева
                lead = 0.16 if dur < 0.25 else (0.09 if dur < 0.40 else 0.04)
                tail_pad = 0.05
                s_time = max(0.0, w_start - lead)
                e_time = min(total_duration_sec, w_end + tail_pad)
                if idx > 0:
                    s_time = max(s_time, words[idx - 1][2] - 0.02)
                if idx + 1 < len(words):
                    e_time = min(e_time, words[idx + 1][1] + 0.02)
            else:
                onset = min(0.04, dur * 0.15)
                tail = min(0.02, dur * 0.08)
                s_time = max(0.0, w_start + onset)
                e_time = min(total_duration_sec, w_end - tail)
                if idx > 0:
                    s_time = max(s_time, words[idx - 1][2])
                if idx + 1 < len(words):
                    e_time = min(e_time, words[idx + 1][1])
            if e_time - s_time < 0.06:
                s_time = max(0.0, w_start - 0.04)
                e_time = min(total_duration_sec, w_end + 0.04)

            s_idx = int(s_time * rate)
            e_idx = int(e_time * rate)
            span = e_idx - s_idx
            if span <= 4:
                continue

            muted_count += 1
            if denoiser is not None and remove_voice_in_span(clean_audio, rate, s_idx, e_idx, denoiser):
                continue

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

        ctx.log(f"[ЦЕНЗОР УСПЕХ] Анализ завершен! Заглушено матов: {muted_count}")
        wavfile.write(out_clean_wav, rate, clean_audio)
        return out_clean_wav, muted_count

    except CancelledError:
        raise
    except Exception as e:
        ctx.log(f"[ЦЕНЗОР ОШИБКА] {str(e)}")
        return None, 0
    finally:
        if os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except Exception:
                pass


def prepare_intro_clip(ctx: PipelineContext, src, ref_video, out_path, target_rms=None, crf=22):
    """Подгоняет своё интро под параметры готового видео, чтобы склейка -c copy не развалилась."""
    src = (src or "").strip()
    if not src or not os.path.exists(src):
        raise RuntimeError("Выберите файл интро")

    _w, _h, _fps, has_audio, dur = probe_media(ctx.ffmpeg_bin, src)
    if not dur:
        raise RuntimeError("Не удалось прочитать интро")
    dur = max(0.5, round(float(dur) * 60.0) / 60.0)
    vid = (ref_video or "").strip()
    vw, vh, _, _, _ = probe_media(ctx.ffmpeg_bin, vid) if vid and os.path.exists(vid) else (None, None, None, None, None)
    vw = vw or 1920
    vh = vh or 1080
    out_fps = 60

    vf = (
        f"scale={vw}:{vh}:force_original_aspect_ratio=decrease,"
        f"pad={vw}:{vh}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,"
        f"fps={out_fps},format=yuv420p,{_COLOR_VF},trim=0:{dur:.4f},setpts=PTS-STARTPTS"
    )
    af_parts = [
        "asetpts=PTS-STARTPTS",
        "aresample=44100:first_pts=0",
        "aformat=sample_fmts=s16:channel_layouts=stereo",
    ]
    if has_audio and target_rms:
        intro_rms = measure_audio_rms(src, ctx.ffmpeg_bin, max_sec=30)
        gain = match_volume_gain(target_rms, intro_rms)
        if abs(gain - 1.0) > 0.08:
            af_parts.append(f"volume={gain:.3f}")
            ctx.log(f"[ИНТРО] Выровнял громкость интро под стрим (x{gain:.2f}).")
    af_parts.append(f"atrim=0:{dur:.4f}")
    af_parts.append(f"apad=whole_dur={dur:.4f}")

    cmd = [ctx.ffmpeg_bin, "-y", "-i", src]
    if not has_audio:
        cmd += ["-f", "lavfi", "-t", f"{dur:.4f}", "-i", "anullsrc=r=44100:cl=stereo", "-map", "0:v", "-map", "1:a"]
    else:
        cmd += ["-map", "0:v", "-map", "0:a"]
    cmd += ["-vf", vf, "-af", ",".join(af_parts), "-t", f"{dur:.4f}"]
    cmd += video_enc_args(ctx.ffmpeg_bin, "ultrafast", crf, out_fps) + _COLOR_ARGS
    cmd += ["-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2", out_path]
    r = ffmpeg_run(cmd, ctx.ffmpeg_bin, ctx.log)
    if r.returncode != 0:
        raise RuntimeError("Интро не подготовилось:\n" + r.stderr.strip()[-300:])
    return probe_media(ctx.ffmpeg_bin, out_path)[4] or dur


def run_montage_pipeline(
    ctx: PipelineContext,
    video_path,
    chat_video_path,
    output_path,
    swears_file,
    png_overlay,
    snap: MontageSnapshot,
    dry_run=False,
):
    """Основной пайплайн вкладки 1 «Монтаж» (полностью независим от UI-фреймворка)."""
    job_dir = tempfile.mkdtemp(prefix="d2s_montage_", dir=_cfg.TEMP_DIR)
    temp_audio = os.path.join(job_dir, "analysis_audio.wav")
    temp_clips_dir = os.path.join(job_dir, "clips_vod")
    temp_list = os.path.join(temp_clips_dir, "list.txt")
    temp_concat_video = os.path.join(job_dir, "concat_raw.mkv")

    temp_chat_clips_dir = os.path.join(job_dir, "clips_chat")
    temp_chat_list = os.path.join(temp_chat_clips_dir, "list_chat.txt")
    do_chat = snap.use_chat and bool(chat_video_path) and os.path.exists(chat_video_path)
    chat_has_alpha = video_has_alpha(ctx.ffmpeg_bin, chat_video_path) if do_chat else False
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
            _check_temp_disk_space(_cfg.TEMP_DIR, min_gb=12.0, log=ctx.log)
        target_mins = snap.target_mins
        total_target_sec = target_mins * 60.0
        ctx.log("=" * 60)
        ctx.log(f"СТАРТ МОНТАЖА СЕРИИ: {os.path.basename(video_path)}")
        if do_chat: ctx.log(f"Подключено видео чата Twitch: {os.path.basename(chat_video_path)}")
        ctx.log(f"Целевой хронометраж: {target_mins} минут ({target_mins//60}ч {target_mins%60}м).")

        # умный добор: расшифровка всего VOD -> DeepSeek ищет яркие моменты, которых нет в монтаже
        smart_rows = None
        smart_key = snap.smart_key
        if snap.smart_fill:
            if not smart_key:
                ctx.log("[ДОБОР] Нет ключа DeepSeek — умный добор пропущен.")
            elif not asr_available():
                ctx.log("[ДОБОР] Движок речи (TinyASR/Whisper) не установлен — умный добор пропущен.")
            else:
                ctx.log("[ДОБОР] Расшифровываю VOD для поиска пропущенных моментов (долго)...")
                try:
                    smart_rows = transcribe_segments(video_path, ctx.log)
                except CancelledError:
                    raise
                except Exception as e:
                    ctx.log(f"[ДОБОР] Расшифровка не удалась: {e}")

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
            ctx.log(f"[ЧАТ-ХАЙП] Подключён JSON чата: {os.path.basename(chat_json_path)}")

        # Извлечение аудио 16 кГц моно с кэшем в памяти (План -> Финал без повторного прогона)
        st_v = os.stat(video_path)
        vod_cache_key = (os.path.abspath(video_path), st_v.st_size, int(st_v.st_mtime))
        if vod_cache_key in ctx.vod_audio_cache:
            audio_16k_f32, rms_values, total_video_dur = ctx.vod_audio_cache[vod_cache_key]
            ctx.log("[АУДИО] Использую кэш аудио/RMS этого VOD (без повторного извлечения).")
            ctx.progress(10.0, "Аудио загружено из кэша")
        else:
            ctx.progress(4.0, "Извлечение аудио и анализ громкости...")
            cmd_audio = [ctx.ffmpeg_bin, "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", temp_audio]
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
            ctx.vod_audio_cache.clear()
            ctx.vod_audio_cache[vod_cache_key] = (audio_16k_f32, rms_values, total_video_dur)
            ctx.progress(10.0, "Анализ аудио завершён")

        map_list = list(snap.maps)
        if not map_list: map_list = [(1, 0.0, total_video_dur)]

        ctx.log(f"Определено карт в серии: {len(map_list)} шт.")

        total_raw_maps_duration = 0.0
        parsed_maps_info = []
        for map_num, m_start, m_end in map_list:
            m_end_c = min(total_video_dur, m_end if m_end is not None else total_video_dur)
            raw_dur = max(10.0, m_end_c - m_start)
            total_raw_maps_duration += raw_dur
            parsed_maps_info.append((map_num, m_start, m_end_c, raw_dur))

        compression_ratio = min(1.0, total_target_sec / max(1.0, total_raw_maps_duration))
        ctx.log(f"[БАЛАНС] Исходная длина карт: {int(total_raw_maps_duration//60)} мин. Сжатие до: {int(total_target_sec//60)} мин (коэффициент {compression_ratio:.2f})")

        # 1. Тизер 12 сек
        teaser_segments = []
        if do_teaser and len(map_list) >= 1:
            ctx.log("Поиск 3 супер-моментов со всей серии для тизера...")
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
            ctx.log("[РЕЖИМ] Включен СТАРЫЙ РЕЖИМ: сохраняем максимум килов без жесткого лимита времени.")
        else:
            ctx.log("[РЕЖИМ] Включен НОВЫЙ РЕЖИМ: строгий отбор под хронометраж.")

        all_story_segments = []
        story_priorities = []
        rms_norm_ref = float(np.percentile(rms_values, 99)) if len(rms_values) else 1.0
        rms_norm_ref = max(rms_norm_ref, 1.0)

        n_maps = max(1, len(parsed_maps_info))
        # Быстрый хайп-анализ JSON чата по всем картам + параллельный CV-детектор по всем картам сразу!
        map_hype_data = {}
        for map_num, m_start, m_end_c, _ in parsed_maps_info:
            map_hype_data[map_num] = analyze_chat_hype(chat_json_path, m_start, m_end_c, ctx.log)

        map_kills_map = {}
        if do_keep_kills and parsed_maps_info:
            ctx.progress(14.0, f"Параллельный анализ килов и боя ({n_maps} карт)...")
            kill_tasks = [
                (mn, ms, me, map_hype_data[mn][0])
                for (mn, ms, me, _md) in parsed_maps_info
            ]
            map_kills_map = detect_maps_kills_parallel(
                video_path, kill_tasks, logger=ctx.log, rms_values=rms_values, max_workers=3,
            )

        for m_idx, (map_num, m_start, m_end_c, m_dur) in enumerate(parsed_maps_info):
            ctx.progress(24.0 + 6.0 * ((m_idx + 1) / n_maps), f"Сборка сцен карты {map_num}/{n_maps}...")
            this_map_budget = m_dur * compression_ratio
            ctx.log(f"--- ОБРАБОТКА КАРТЫ {map_num} (длина {int(m_dur//60)} мин) ---")

            map_segs = []
            used_map_budget = 0.0

            # 1. Драфт (пики) и Трон — высший приоритет (10000), никогда не выкидываются
            draft_min = snap.draft_mins[map_num - 1] if (map_num - 1) < len(snap.draft_mins) else 1.5
            intro_len = max(0.0, draft_min * 60.0) if snap.keep_intro else 0.0
            intro_len = min(intro_len, max(0.0, m_dur - 60.0))
            if intro_len > 0 and m_dur > 180:
                map_segs.append({'range': [m_start, m_start + intro_len], 'priority': 10000.0})
                used_map_budget += intro_len
                ctx.log(f"[ДРАФТ] Карта {map_num}: сохранено {intro_len / 60.0:.1f} мин с начала карты.")

            outro_len = 120.0 if snap.keep_outro else 0.0
            if outro_len > 0 and m_dur > (intro_len + outro_len + 60):
                map_segs.append({'range': [m_end_c - outro_len, m_end_c], 'priority': 10000.0})
                used_map_budget += outro_len

            chat_hype_curve, chat_hype_moments = map_hype_data[map_num]

            # 2b. Результаты детектора файтов v3 по ВСЕЙ карте (без мёртвых зон у драфта/трона!)
            # Приоритет зависит от реального числа килов (kill_count) + активности боя + хайпа чата
            cv_kill_segments = map_kills_map.get(map_num, []) if do_keep_kills else []
            if cv_kill_segments:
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
                    ctx.log(f"[ЧАТ-ХАЙП] Карта {map_num}: добавлено моментов без килов: {added_hype}.")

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
                    picks = deepseek_find_moments(fresh, smart_key, log=ctx.log)
                    added = 0
                    for pt, why in picks:
                        seg = [max(m_start, pt - 8.0), min(m_end_c, pt + 12.0)]
                        if any(seg[0] < b and a < seg[1] for a, b in covered):
                            continue
                        map_segs.append({'range': seg, 'priority': 2000.0})
                        covered.append(seg)
                        added += 1
                        ctx.log(f"[ДОБОР] +{format_time_hms(seg[0])} — {why}")
                    if added:
                        ctx.log(f"[ДОБОР] Карта {map_num}: добавлено моментов {added}.")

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
        if (all_story_segments or teaser_segments) and asr_available():
            check_cancelled()
            ctx.progress(32.0, "Поиск пауз речи на границах склеек (Silero VAD)...")
            all_for_speech = teaser_segments + all_story_segments
            windows = build_speech_boundary_windows(all_for_speech, total_video_dur)
            ctx.log(f"[РЕЧЬ] Проверяю границы {len(all_for_speech)} кусков ({len(windows)} окон)...")
            phrases = detect_speech_intervals_vad(audio_16k_f32, windows, ctx.log)
            if phrases is None:
                phrases = transcribe_speech_intervals(video_path, windows, ctx.log)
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
                ctx.log(f"[РЕЧЬ] Поправлено кусков: {moved}, после склейки: {len(all_story_segments)}.")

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
                    ctx.log(f"[БАЛАНС] Убрано {len(dropped)} второстепенных сцен для удержания хронометража (файты и трон сохранены).")

        total_s = teaser_total_s + sum(e - s for s, e in all_story_segments)
        ctx.log("=" * 60)
        ctx.log(f"ВСЕ КАРТЫ СОБРАНЫ: {len(all_story_segments)} сцен. Хронометраж: {int(total_s//60)} мин ({int(total_s//3600)}ч {int((total_s%3600)//60)}м).")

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
                    intro_dur = probe_media(ctx.ffmpeg_bin, intro_src)[4] or 0.0
                    intro_dur = round(float(intro_dur) * 60.0) / 60.0 if intro_dur else 0.0
                else:
                    do_tg_intro = False
            else:
                os.makedirs(temp_clips_dir, exist_ok=True)
                ctx.log("[ИНТРО] Готовлю своё интро...")
                try:
                    intro_dur = prepare_intro_clip(
                        ctx,
                        snap.custom_intro_file,
                        video_path,
                        os.path.join(temp_clips_dir, "custom_intro.mkv"),
                        target_rms=stream_rms,
                        crf=slice_crf,
                    ) or 0.0
                except CancelledError:
                    raise
                except Exception as e:
                    ctx.log(f"[ИНТРО] Не подготовилось, пропускаю: {e}")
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
            _, _, _, ad_cut_has_audio, raw_ad_dur = probe_media(ctx.ffmpeg_bin, ad_cut_file)
            ad_cut_dur = round(float(raw_ad_dur) * 60.0) / 60.0 if raw_ad_dur else 0.0
            if ad_cut_has_audio and stream_rms:
                ad_rms = measure_audio_rms(ad_cut_file, ctx.ffmpeg_bin, max_sec=60)
                ad_gain = match_volume_gain(stream_rms, ad_rms)
                if abs(ad_gain - 1.0) > 0.08:
                    ctx.log(f"[РЕКЛАМА] Выровнял громкость рекламы под стрим (x{ad_gain:.2f}).")

            base_dur_out = total_s  # уже включает intro_dur
            intro_s = teaser_total_s
            intro_e = teaser_total_s + intro_dur
            all_out_segs = teaser_segments + all_story_segments

            for req_t in ad_req_times:
                check_cancelled()
                # Не режем само интро пополам: если тайминг попал в интро, сдвигаем сразу после него
                if do_tg_intro and intro_dur > 0 and intro_s <= req_t <= intro_e:
                    ctx.log(f"[РЕКЛАМА] {format_time_hms(req_t)} попадает на интро — переношу после интро ({format_time_hms(intro_e + 1.0)}).")
                    req_t = intro_e + 1.0
                if req_t <= 1.0 or req_t >= base_dur_out - 1.0:
                    ctx.log(f"[РЕКЛАМА] Тайминг {format_time_hms(req_t)} за пределами ролика — пропуск.")
                    continue
                # Переводим время в temp_concat_video во время без интро -> затем в время исходного VOD
                no_intro_t = req_t - intro_dur if (do_tg_intro and intro_dur > 0 and req_t > intro_e) else req_t
                src_t = output_to_source_time(all_out_segs, no_intro_t)
                if src_t is None:
                    continue
                ad_win = [(max(0.0, src_t - 35.0), min(total_video_dur, src_t + 35.0))]
                ad_phrases = detect_speech_intervals_vad(audio_16k_f32, ad_win)
                if ad_phrases is None:
                    ad_phrases = transcribe_speech_intervals(video_path, ad_win, ctx.log)
                best_src = find_nearest_silence(src_t, ad_phrases, 0.0, total_video_dur, search_radius=30.0)
                if best_src is None:
                    ctx.log(f"[РЕКЛАМА] Около {format_time_hms(req_t)} (±30с) стример говорит без пауз — пропуск.")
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
                    ctx.log(f"[РЕКЛАМА] Тишина — ставлю ролик на {format_time_hms(chosen_out)}.")
                else:
                    ctx.log(f"[РЕКЛАМА] Сдвинул на ближайшую паузу ({shift_s:+.1f}с) -> {format_time_hms(chosen_out)}.")

        if dry_run:
            ctx.log("=" * 60)
            ctx.log("[ПЛАН НАРЕЗКИ — БЕЗ РЕНДЕРА]")
            ctx.log(f"Тизер: {len(teaser_segments)} фрагм. ({int(teaser_total_s)} с)")
            for i, (s, e) in enumerate(teaser_segments, 1):
                ctx.log(f"  Хук #{i}: {format_time_hms(s)} -> {format_time_hms(e)} ({int(e - s)} с)")
            if do_tg_intro and intro_dur > 0:
                ctx.log(f"Своё интро: после хука ({intro_dur:.1f} с)")
            ctx.log(f"Основной монтаж: {len(all_story_segments)} сцен")
            for i, (s, e) in enumerate(all_story_segments, 1):
                ctx.log(f"  Сцена #{i:02d}: {format_time_hms(s)} -> {format_time_hms(e)} ({int(e - s)} с)")
            if ad_cut_points:
                ctx.log("Реклама: " + ", ".join(format_time_hms(t) for t in ad_cut_points))
            ctx.log(f"Итоговый хронометраж: {int(total_s // 60)} мин ({int(total_s // 3600)}ч {int((total_s % 3600) // 60)}м)")
            ctx.log("=" * 60)
            ctx.on_info(
                "План нарезки",
                f"Сцен: {len(all_story_segments)} (+ хук {len(teaser_segments)})\n"
                f"Итоговый хронометраж: {int(total_s // 60)} мин ({int(total_s // 3600)}ч {int((total_s % 3600) // 60)}м)\n"
                f"Подробности в консоли событий."
            )
            return

        os.makedirs(temp_clips_dir, exist_ok=True)
        if do_chat: os.makedirs(temp_chat_clips_dir, exist_ok=True)

        clip_names = []
        chat_clip_names = []

        ctx.log("Покадрово точная нарезка (Frame-Accurate) с плавными переходами...")

        vid_w, vid_h, _, _, _ = probe_media(ctx.ffmpeg_bin, video_path)
        vid_w, vid_h = vid_w or 1920, vid_h or 1080
        teaser_cam_vf = ""
        teaser_blur_zones = []
        if snap.teaser_cam_on:
            tx, ty, tw_, th_ = snap.teaser_cam_box
            if tw_ > 40 and th_ > 40:
                teaser_cam_vf = (f"crop={tw_}:{th_}:{tx}:{ty},"
                                 f"scale={vid_w}:{vid_h}:force_original_aspect_ratio=increase,"
                                 f"crop={vid_w}:{vid_h},setsar=1,")
                ctx.log(f"[ХУК] Крупный план вебки: {tw_}x{th_} в {tx},{ty}")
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
                    ctx.log(f"[ХУК] Начальная нарезка: размытие применено до зума вебки ({len(teaser_blur_zones)} обл.).")

        all_cut_segs = teaser_segments + all_story_segments
        n_cuts = len(all_cut_segs)
        workers = 1 if use_qsv(ctx.ffmpeg_bin) else min(3, max(1, (os.cpu_count() or 2) // 2))
        if workers > 1 and n_cuts > 1:
            ctx.log(f"[НАРЕЗКА] Параллельная нарезка {n_cuts} кусков в {workers} потоках...")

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
                    *video_enc_args(ctx.ffmpeg_bin, "ultrafast", slice_crf, 60),
                    *_COLOR_ARGS,
                    "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
                ]
            else:
                slice_enc_args = [
                    "-vf", base_vf,
                    "-af", base_af,
                    *video_enc_args(ctx.ffmpeg_bin, "ultrafast", slice_crf, 60),
                    *_COLOR_ARGS,
                    "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
                ]

            cmd_cut = [ctx.ffmpeg_bin, "-y", "-ss", str(ts), "-to", str(te), "-i", video_path] + slice_enc_args + [os.path.join(temp_clips_dir, fn)]
            res_cut = ffmpeg_run(cmd_cut, ctx.ffmpeg_bin, ctx.log)
            if res_cut.returncode != 0:
                raise RuntimeError(f"Кусок {fn} не вырезался:\n{res_cut.stderr.strip()[-300:]}")

            cfn = None
            if do_chat:
                cfn = f"chat_{tidx:04d}{chat_ext}"
                if chat_has_alpha:
                    chat_vf = "format=rgba,setpts=PTS-STARTPTS"
                    if do_smooth and dur > 1.2:
                        chat_vf += f",fade=t=in:st=0:d=0.18:alpha=1,fade=t=out:st={dur - 0.18:.2f}:d=0.18:alpha=1"
                    cmd_ccut = [ctx.ffmpeg_bin, "-y", "-ss", str(ts), "-to", str(te), "-i", chat_video_path,
                                "-vf", chat_vf, "-c:v", "qtrle", "-pix_fmt", "rgba", "-r", "30",
                                "-an", os.path.join(temp_chat_clips_dir, cfn)]
                else:
                    chat_vf = "setpts=PTS-STARTPTS"
                    if do_smooth and dur > 1.2:
                        chat_vf += f",fade=t=in:st=0:d=0.18,fade=t=out:st={dur - 0.18:.2f}:d=0.18"
                    cmd_ccut = [ctx.ffmpeg_bin, "-y", "-ss", str(ts), "-to", str(te), "-i", chat_video_path,
                                "-vf", chat_vf] + video_enc_args(ctx.ffmpeg_bin, "ultrafast", 22, 60) + [
                                "-an", os.path.join(temp_chat_clips_dir, cfn)]
                res_ccut = ffmpeg_run(cmd_ccut, ctx.ffmpeg_bin, ctx.log)
                if res_ccut.returncode != 0:
                    raise RuntimeError(f"Чат {cfn} не вырезался:\n{res_ccut.stderr.strip()[-300:]}")
            return tidx, fn, cfn

        cut_results = {}
        cut_t0 = time.time()
        ctx.progress(40.0, f"Нарезка кусков: 0/{n_cuts}")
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
                    ctx.progress(40.0 + 30.0 * (done_cnt / max(1, n_cuts)),
                                      f"Нарезка кусков: {done_cnt}/{n_cuts}", eta)
                    if done_cnt % 5 == 0 or done_cnt == n_cuts:
                        ctx.log(f"[НАРЕЗКА] Готово кусков: {done_cnt}/{n_cuts}")
        else:
            for i, (ts, te) in enumerate(all_cut_segs):
                tidx, fn, cfn = _cut_one(i, ts, te)
                cut_results[tidx] = (fn, cfn)
                done_cnt = i + 1
                el = max(0.1, time.time() - cut_t0)
                eta = (el / done_cnt) * (n_cuts - done_cnt)
                ctx.progress(40.0 + 30.0 * (done_cnt / max(1, n_cuts)),
                                  f"Нарезка кусков: {done_cnt}/{n_cuts}", eta)
                if done_cnt % 5 == 0 or done_cnt == n_cuts:
                    ctx.log(f"[НАРЕЗКА] Готово кусков: {done_cnt}/{n_cuts}")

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
                ch_w, ch_h_src, _, _, _ = probe_media(ctx.ffmpeg_bin, chat_video_path)
                ch_w, ch_h_src = ch_w or 340, ch_h_src or 550
                cfn = f"chat_custom_intro{chat_ext}"
                if chat_has_alpha:
                    ci_cmd = [
                        ctx.ffmpeg_bin, "-y", "-f", "lavfi",
                        "-i", f"color=c=black@0.0:s={ch_w}x{ch_h_src}:r=30:d={intro_dur:.4f}",
                        "-vf", "format=rgba,setpts=PTS-STARTPTS",
                        "-c:v", "qtrle", "-pix_fmt", "rgba",
                        "-an", os.path.join(temp_chat_clips_dir, cfn),
                    ]
                else:
                    ci_cmd = (
                        [ctx.ffmpeg_bin, "-y", "-f", "lavfi",
                         "-i", f"color=c=black:s={ch_w}x{ch_h_src}:r=60:d={intro_dur:.4f}",
                         "-vf", "format=yuv420p,setpts=PTS-STARTPTS"] +
                        video_enc_args(ctx.ffmpeg_bin, "ultrafast", 22, 60) + [
                         "-an", os.path.join(temp_chat_clips_dir, cfn)]
                    )
                r_ci = ffmpeg_run(ci_cmd, ctx.ffmpeg_bin, ctx.log)
                if r_ci.returncode != 0:
                    ctx.log("[ЧАТ] Не удалось собрать паузу чата под интро — чат отключён.")
                    do_chat = False
                else:
                    chat_clip_names.insert(len(teaser_segments), cfn)
            ctx.log(f"[ИНТРО] Вставлено после хука (после {len(teaser_segments)} роликов), длина {intro_dur:.1f} с.")

        ctx.progress(72.0, "Склейка фрагментов (-c copy)...")
        _write_concat_list(temp_list, clip_names)
        cmd_concat = [ctx.ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", os.path.abspath(temp_concat_video)]
        res_c = _run_tracked(cmd_concat, cwd=temp_clips_dir)
        if res_c.returncode != 0: raise RuntimeError(f"Ошибка склейки фрагментов:\n{res_c.stderr[-300:]}")

        if do_chat:
            _write_concat_list(temp_chat_list, chat_clip_names)
            cmd_cconcat = [ctx.ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", "list_chat.txt", "-c", "copy", os.path.abspath(temp_concat_chat)]
            res_cc = _run_tracked(cmd_cconcat, cwd=temp_chat_clips_dir)
            if res_cc.returncode != 0: raise RuntimeError(f"Ошибка склейки чата:\n{res_cc.stderr[-300:]}")

        # 4. Цензура матов
        if do_censor:
            ctx.progress(75.0, "Цензура матов (Whisper)...")
            ctx.log("=" * 60)
            clean_audio_wav, muted_count = mute_audio_data(ctx, temp_concat_video, swears_file)

        # 5. ФИНАЛЬНЫЙ РЕНДЕР
        ctx.progress(80.0, "Финальный рендер видео...")
        ctx.log("=" * 60)
        ctx.log("ФИНАЛЬНЫЙ РЕНДЕР: наложение слоев и экспорт в MP4...")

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
            ctx.log(f"[РАЗМЫТИЕ] Применено областей размытия: {len(blur_zones)} шт.")

        if do_overlay:
            bx, by, bw, bh = snap.banner_box

            real_png = remove_fake_checkerboard_transparency(png_overlay, ctx.log)
            logo_idx = inputs.count("-i")
            inputs.extend(["-i", real_png])

            target_w = int(bw * 1.5)
            target_h = int(bh * 1.5)
            cx_pt = bx + bw // 2
            cy_pt = by + bh // 2
            pos_x = max(0, min(vid_w - target_w, cx_pt - target_w // 2))
            pos_y = max(0, min(vid_h - target_h, cy_pt - target_h // 2))

            ctx.log(f"[ОВЕРЛЕЙ 1.5x] Баннер {bw}x{bh} -> Закрываем оверлеем {target_w}x{target_h} px в X={pos_x}, Y={pos_y}")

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

        enc_flags = video_enc_args(ctx.ffmpeg_bin, "ultrafast", 22, 60)

        # вставка рекламы в готовый ролик (1 или несколько точек, один проход кодирования)
        if ad_cut_points:
            W, H, _, _, _ = probe_media(ctx.ffmpeg_bin, temp_concat_video)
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
            cmd_final = [ctx.ffmpeg_bin, "-y"] + inputs + [
                "-filter_complex", ";".join(filter_chains),
                "-map", f"[{cur_v}]",
                "-map", "[a_out]",
            ] + enc_flags + [
                "-c:a", "aac", "-b:a", "192k",
                "-shortest", output_path
            ]
            run_ffmpeg_with_progress(
                cmd_final, total_s, ctx.log,
                progress_cb=lambda frac, fps_s, eta: ctx.progress(
                    80.0 + 18.0 * frac, f"Финальный рендер: {frac * 100:.0f}% ({fps_s} FPS)", eta
                ),
            )
        else:
            cmd_mux = [
                ctx.ffmpeg_bin, "-y", "-i", temp_concat_video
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
            ctx.log(f"[ОТЧЕТ] Текстовый файл со склейками сохранен: {os.path.basename(saved_report)}")

        tg_saved_files = []
        if do_tg_full and parsed_maps_info:
            tg_saved_files = export_full_maps_for_telegram(
                ctx.ffmpeg_bin, video_path, output_path, parsed_maps_info,
                limit_label=tg_full_limit, log=ctx.log,
            )

        ctx.log("=" * 60)
        ctx.log(f"[УСПЕХ] Ролик успешно смонтирован: {output_path}")
        tg_note = f"\nПолных каток для ТГ (без цензуры): {len(tg_saved_files)} шт." if tg_saved_files else ""
        ctx.on_info(
            "Успех!",
            f"Ролик готов!\nХронометраж: {int(total_s//60)} мин ({int(total_s//3600)}ч {int((total_s%3600)//60)}м)\nФайл с таймкодами и склейками сохранен рядом с видео!{tg_note}"
        )

    except CancelledError:
        ctx.log("[СИСТЕМА] Монтаж остановлен пользователем.")
    except Exception as e:
        err_msg = str(e)
        ctx.log(f"[ОШИБКА] {err_msg}")
        ctx.on_error("Ошибка", err_msg)

    finally:
        if clean_audio_wav and os.path.exists(clean_audio_wav):
            try: os.remove(clean_audio_wav)
            except Exception: pass
        shutil.rmtree(job_dir, ignore_errors=True)
        ctx.on_done()


def run_react_pipeline(
    ctx: PipelineContext,
    vid,
    chat_vid,
    out,
    sw_file,
    png_file,
    parsed_fragments,
    max_pause_sec,
    cut_donations,
    mode_text,
    do_chat,
    do_overlay,
    do_react_censor,
    r_chat_box,
    r_banner_box,
):
    """Пайплайн вкладки 2 «Реакции / Кейсы / IRL»."""
    job_dir = tempfile.mkdtemp(prefix="d2s_react_", dir=_cfg.TEMP_DIR)
    temp_dir = os.path.join(job_dir, "clips")
    temp_list = os.path.join(temp_dir, "list.txt")
    temp_concat = os.path.join(job_dir, "react_concat.mkv")

    temp_chat_dir = os.path.join(job_dir, "chat_clips")
    temp_chat_list = os.path.join(temp_chat_dir, "list_chat.txt")
    chat_has_alpha = video_has_alpha(ctx.ffmpeg_bin, chat_vid) if do_chat else False
    chat_ext = ".mov" if chat_has_alpha else ".mkv"
    temp_concat_chat = os.path.join(job_dir, f"react_concat_chat{chat_ext}")

    clean_audio_wav = None
    cap = None

    try:
        os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
        os.makedirs(temp_dir, exist_ok=True)
        if do_chat:
            os.makedirs(temp_chat_dir, exist_ok=True)

        ctx.log("=" * 60)
        ctx.log(f"СТАРТ МОНТАЖА РЕАКЦИИ / КЕЙСОВ: {len(parsed_fragments)} фрагментов...")
        ctx.progress(5.0, "Реакции: чтение видео...")

        cap = cv2.VideoCapture(vid)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_sec = total_frames / fps
        _ff_dur = media_duration(vid, ctx.ffmpeg_bin)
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
            ctx.log("[РЕЖИМ] Реакция: видео сохраняется целиком, без вырезания пауз и донатов.")

        all_final_segments = []

        for frag_idx, (seg_start, seg_end) in enumerate(normalized_fragments):
            check_cancelled()
            seg_duration = seg_end - seg_start
            ctx.log(
                f"--- ОБРАБОТКА ФРАГМЕНТА #{frag_idx+1} "
                f"({int(seg_start//3600)}ч {int((seg_start%3600)//60):02d}м -> "
                f"{int(seg_end//3600)}ч {int((seg_end%3600)//60):02d}м, длина: {int(seg_duration//60)} мин) ---"
            )

            if is_reaction:
                all_final_segments.append([seg_start, seg_end])
                ctx.log(f"[РЕАКЦИЯ] Фрагмент #{frag_idx+1} сохранён целиком.")
                continue

            sample_interval = 1.0
            sample_times = np.arange(seg_start, seg_end, sample_interval)
            motion_scores = np.zeros(len(sample_times))
            prev_crop = None

            for idx, t in enumerate(sample_times):
                check_cancelled()
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ret, frame = cap.read()
                if not ret or frame is None:
                    ctx.log(f"[ВНИМАНИЕ] Не удалось прочитать кадр на {int(t)} с — остаток фрагмента оставляю без нарезки.")
                    motion_scores[idx:] = 999.0
                    break
                h, w = frame.shape[:2]
                crop = cv2.cvtColor(frame[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)], cv2.COLOR_BGR2GRAY)
                crop_small = cv2.resize(crop, (160, 90))
                if prev_crop is not None:
                    diff = cv2.absdiff(crop_small, prev_crop)
                    motion_scores[idx] = np.mean(diff)
                prev_crop = crop_small
                if idx and idx % 300 == 0:
                    ctx.log(f"[АНАЛИЗ] Фрагмент #{frag_idx+1}: {idx}/{len(sample_times)} с")

            donation_ranges = []
            if cut_donations and asr_available():
                ctx.log(f"Поиск донатов во фрагменте #{frag_idx+1}...")
                temp_wav = os.path.join(job_dir, f"temp_react_whisper_{frag_idx}.wav")
                _run_tracked([
                    ctx.ffmpeg_bin, "-y", "-ss", str(seg_start), "-to", str(seg_end),
                    "-i", vid, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", temp_wav,
                ])
                for w_txt, w_st, w_en in transcribe_words_wav(temp_wav, log=ctx.log):
                    clean_w = re.sub(r"[^\w]", "", w_txt).lower()
                    if clean_w in DONATION_TRIGGERS:
                        abs_st = seg_start + w_st - 2.0
                        abs_en = seg_start + w_en + 8.0
                        donation_ranges.append([max(seg_start, abs_st), min(seg_end, abs_en)])
                if os.path.exists(temp_wav):
                    os.remove(temp_wav)

            donation_ranges.sort(key=lambda x: x[0])
            merged_donations = []
            for d_r in donation_ranges:
                if not merged_donations:
                    merged_donations.append(d_r)
                elif d_r[0] <= merged_donations[-1][1] + 3.0:
                    merged_donations[-1][1] = max(merged_donations[-1][1], d_r[1])
                else:
                    merged_donations.append(d_r)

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
                if not frag_final:
                    frag_final.append(seg)
                elif seg[0] <= frag_final[-1][1] + 0.5:
                    frag_final[-1][1] = max(frag_final[-1][1], seg[1])
                else:
                    frag_final.append(seg)
            all_final_segments.extend(frag_final)

        cap.release()
        cap = None

        ctx.log(f"[РЕЗУЛЬТАТ] Сформировано {len(all_final_segments)} непрерывных сцен.")
        clip_names = []
        chat_clip_names = []
        slice_args = [
            "-vf", "setpts=PTS-STARTPTS", "-af", "asetpts=PTS-STARTPTS,aresample=44100:first_pts=0",
        ] + video_enc_args(ctx.ffmpeg_bin, "ultrafast", 22, 60) + [
            "-c:a", "pcm_s16le", "-ar", "44100",
        ]

        n_s = max(1, len(all_final_segments))
        for idx, (st, en) in enumerate(all_final_segments):
            check_cancelled()
            ctx.progress(30.0 + 40.0 * (idx / n_s), f"Реакции: нарезка {idx+1}/{n_s}...")
            fn = f"react_{idx:04d}.mkv"
            clip_path = os.path.join(temp_dir, fn)
            cmd = [ctx.ffmpeg_bin, "-y", "-ss", str(st), "-to", str(en), "-i", vid] + slice_args + [clip_path]
            res = ffmpeg_run(cmd, ctx.ffmpeg_bin, ctx.log)
            if res.returncode != 0 or not os.path.exists(clip_path) or os.path.getsize(clip_path) < 1024:
                raise RuntimeError(f"Не удалось нарезать сцену #{idx+1} ({st:.1f}–{en:.1f} с): {res.stderr.strip()[-300:]}")
            clip_names.append(fn)

            if do_chat:
                cfn = f"chat_{idx:04d}{chat_ext}"
                chat_path = os.path.join(temp_chat_dir, cfn)
                if chat_has_alpha:
                    cmd_c = [
                        ctx.ffmpeg_bin, "-y", "-ss", str(st), "-to", str(en), "-i", chat_vid,
                        "-vf", "format=rgba,setpts=PTS-STARTPTS",
                        "-c:v", "qtrle", "-pix_fmt", "rgba", "-r", "30", "-an", chat_path,
                    ]
                else:
                    cmd_c = (
                        [ctx.ffmpeg_bin, "-y", "-ss", str(st), "-to", str(en), "-i", chat_vid,
                         "-vf", "setpts=PTS-STARTPTS"]
                        + video_enc_args(ctx.ffmpeg_bin, "ultrafast", 22, 60)
                        + ["-an", chat_path]
                    )
                res = ffmpeg_run(cmd_c, ctx.ffmpeg_bin, ctx.log)
                if res.returncode != 0 or not os.path.exists(chat_path) or os.path.getsize(chat_path) < 1024:
                    ctx.log("[ЧАТ] Не удалось нарезать чат — накладывать не буду.")
                    do_chat = False
                else:
                    chat_clip_names.append(cfn)

        ctx.progress(72.0, "Реакции: склейка фрагментов...")
        _write_concat_list(temp_list, clip_names)
        res = _run_tracked(
            [ctx.ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", os.path.abspath(temp_concat)],
            cwd=temp_dir,
        )
        if res.returncode != 0 or not os.path.exists(temp_concat) or os.path.getsize(temp_concat) < 1024:
            raise RuntimeError(f"Не удалось склеить сцены: {res.stderr.strip()[-300:]}")

        if do_chat:
            _write_concat_list(temp_chat_list, chat_clip_names)
            res = _run_tracked(
                [ctx.ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", "list_chat.txt", "-c", "copy", os.path.abspath(temp_concat_chat)],
                cwd=temp_chat_dir,
            )
            if res.returncode != 0 or not os.path.exists(temp_concat_chat) or os.path.getsize(temp_concat_chat) < 1024:
                ctx.log("[ЧАТ] Не удалось склеить чат — накладывать не буду.")
                do_chat = False

        if do_react_censor:
            ctx.progress(76.0, "Реакции: цензура матов...")
            clean_audio_wav, _ = mute_audio_data(ctx, temp_concat, sw_file)

        inputs = ["-i", temp_concat]
        filter_chains = []
        cur_v = "0:v"

        if do_overlay:
            bx, by, bw, bh = r_banner_box
            real_png = remove_fake_checkerboard_transparency(png_file, ctx.log)
            if not real_png or not os.path.exists(real_png):
                ctx.log("[ОВЕРЛЕЙ] PNG не найден — пропускаю наложение.")
                do_overlay = False
            else:
                logo_idx = len(inputs) // 2
                inputs.extend(["-i", real_png])
                target_w = int(bw * 1.5)
                target_h = int(bh * 1.5)
                cx_pt = bx + bw // 2
                cy_pt = by + bh // 2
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

        ctx.progress(82.0, "Реакции: финальный рендер...")
        enc = video_enc_args(ctx.ffmpeg_bin, "faster", 20, 60) + ["-c:a", "aac", "-b:a", "192k"]
        expected_duration = sum(en - st for st, en in all_final_segments)
        if filter_chains:
            audio_src = f"{len(inputs)//2}:a:0" if clean_audio_wav else "0:a:0"
            if clean_audio_wav:
                inputs.extend(["-i", clean_audio_wav])
            cmd_final = (
                [ctx.ffmpeg_bin, "-y"] + inputs
                + ["-filter_complex", ";".join(filter_chains), "-map", f"[{cur_v}]", "-map", audio_src]
                + enc + [out]
            )
        else:
            cmd_final = [ctx.ffmpeg_bin, "-y", "-i", temp_concat]
            if clean_audio_wav:
                cmd_final.extend(["-i", clean_audio_wav, "-map", "0:v:0", "-map", "1:a:0"] + enc + [out])
            else:
                cmd_final.extend(["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out])

        res = ffmpeg_run(cmd_final, ctx.ffmpeg_bin, ctx.log)
        if res.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) < 1024:
            raise RuntimeError(f"Финальный рендер не удался: {res.stderr.strip()[-500:]}")

        actual_duration = media_duration(out, ctx.ffmpeg_bin)
        if actual_duration is None:
            ctx.log("[ПРОВЕРКА] Не удалось прочитать длительность готового файла.")
        else:
            diff = actual_duration - expected_duration
            ctx.log(f"[ПРОВЕРКА] Ожидалось {expected_duration:.1f} с, получилось {actual_duration:.1f} с (разница {diff:+.1f} с).")
            if abs(diff) > 2.0:
                ctx.log("[ВНИМАНИЕ] Длительность отличается больше чем на 2 секунды — проверьте файл.")

        ctx.progress(100.0, "Реакции: готово")
        ctx.log(f"[УСПЕХ] Готово! Сохранено в: {out}")
        ctx.on_info("Готово!", f"Все фрагменты смонтированы и склеены!\nФайл: {os.path.basename(out)}")
    except CancelledError:
        ctx.log("[РЕАКЦИИ] Остановлено пользователем.")
    except Exception as e:
        ctx.log(f"[ОШИБКА] {e}")
        ctx.on_error("Ошибка", str(e))
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if clean_audio_wav and os.path.exists(clean_audio_wav):
            try:
                os.remove(clean_audio_wav)
            except Exception:
                pass
        shutil.rmtree(job_dir, ignore_errors=True)
        ctx.on_done()


def run_clips_pipeline(
    ctx: PipelineContext,
    channel,
    range_code,
    limit,
    out,
    do_titles,
    title_anim,
    do_fade,
    do_censor,
    sw_file,
    do_overlay,
    manual_boxes,
    extra_boxes,
    manual_ref,
):
    """Пайплайн вкладки 3 «Клипы»."""
    temp_dir = tempfile.mkdtemp(prefix="d2s_clips_", dir=_cfg.TEMP_DIR)
    try:
        ctx.progress(10.0, f"Клипы: скачивание топ-{limit} ({channel})...")
        clip_items = download_top_twitch_clips_ytdlp(channel, range_code, limit, temp_dir, ctx.log)
        if not clip_items:
            raise RuntimeError("Не удалось скачать клипы.")

        ctx.progress(45.0, f"Клипы: сборка {len(clip_items)} клипов...")
        ctx.log(f"[КЛИПЫ] Скачано {len(clip_items)}. Накладываю титры и собираю сборник...")
        build_clips_compilation(
            clip_items, out, ctx.ffmpeg_bin,
            titles=do_titles, fade=do_fade, blur_banner=do_overlay,
            log=ctx.log, title_anim=title_anim,
            manual_boxes=manual_boxes or None,
            extra_boxes=extra_boxes or None,
            manual_ref=manual_ref,
        )

        if do_censor and asr_available():
            ctx.progress(80.0, "Клипы: цензура матов...")
            ctx.log("[КЛИПЫ] Заглушка матов...")
            clean_wav, muted = mute_audio_data(ctx, out, sw_file)
            if clean_wav and os.path.exists(clean_wav):
                tmp_out = out + ".muted.mp4"
                r = _run_tracked([
                    ctx.ffmpeg_bin, "-y", "-i", out, "-i", clean_wav,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", tmp_out,
                ])
                if r.returncode == 0:
                    os.replace(tmp_out, out)
                try:
                    os.remove(clean_wav)
                except Exception:
                    pass
                ctx.log(f"[КЛИПЫ] Заглушено матов: {muted}")

        ctx.progress(100.0, "Клипы: сборник готов")
        ctx.log(f"[УСПЕХ] Сборник готов: {out}")
        ctx.on_info("Готово!", f"Клипы собраны!\n{out}")
    except CancelledError:
        ctx.log("[КЛИПЫ] Остановлено пользователем.")
    except Exception as e:
        ctx.log(f"[ОШИБКА] {e}")
        ctx.on_error("Ошибка", str(e))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        ctx.on_done()


def run_shorts_pipeline(
    ctx: PipelineContext,
    vid,
    out_dir,
    cam1,
    cam2,
    use_cam2,
    count,
    short_dur,
    smart_on,
    do_censor_req,
    shorts_sw_file,
    ad_file,
):
    """Пайплайн вкладки 4 «Shorts 9:16»."""
    cam_x, cam_y, cam_w, cam_h = cam1
    cam2_x, cam2_y, cam2_w, cam2_h = cam2
    job_dir = tempfile.mkdtemp(prefix="d2s_shorts_", dir=_cfg.TEMP_DIR)
    temp_audio = os.path.join(job_dir, "shorts_audio.wav")
    try:
        ctx.progress(5.0, "Shorts: анализ аудио...")
        _run_tracked([ctx.ffmpeg_bin, "-y", "-i", vid, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", temp_audio])
        _rate, raw_pcm = wavfile.read(temp_audio)
        data = raw_pcm.astype(np.float32)
        window_size = 16000
        num_windows = len(data) // window_size
        if num_windows > 0:
            rms_values = np.sqrt(np.mean(data[:num_windows * window_size].reshape(num_windows, window_size) ** 2, axis=1))
        else:
            rms_values = np.zeros(0, dtype=np.float32)

        pks, _ = find_peaks(rms_values, distance=short_dur + 5)
        pool = sorted(pks, key=lambda p: rms_values[p], reverse=True)[:max(count * 3, count)]
        smart_key = (ctx.deepseek_key or "").strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if smart_on and smart_key and asr_available():
            ctx.progress(15.0, "Shorts: оценка кандидатов DeepSeek...")
            ctx.log(f"[SHORTS] Оцениваю {len(pool)} кандидатов через DeepSeek...")
            chosen_peaks = deepseek_pick_shorts(pool, vid, short_dur, smart_key, count, ctx.log)
            if not chosen_peaks:
                chosen_peaks = sorted(pool[:count])
        else:
            chosen_peaks = sorted(pool[:count])
        ctx.log(f"[SHORTS] Отобрано моментов: {len(chosen_peaks)}")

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
        ad_dur = None
        if ad_file:
            ad_cov, ad_green, ad_dur = ad_probe(ctx.ffmpeg_bin, ad_file)
            chroma = ad_dur is not None and ad_green is not None and ad_green > 40.0
            if chroma:
                ctx.log("[РЕКЛАМА] Хромакей: зелёный фон вырезается, ролик ложится поверх шорта.")
            elif ad_cov is not None and ad_cov < 30.0:
                ctx.log(f"[РЕКЛАМА] ВНИМАНИЕ: ролик займёт {ad_cov:.0f}% кадра, DotaUp платит только от 30%")
            elif ad_cov:
                ctx.log(f"[РЕКЛАМА] Ролик займёт {ad_cov:.0f}% кадра, вставка перед пиком.")

        do_shorts_censor = do_censor_req and asr_available()
        if do_shorts_censor and (not shorts_sw_file or not os.path.exists(shorts_sw_file)):
            ctx.log("[SHORTS] Словарь матов не найден — цензура пропущена.")
            do_shorts_censor = False

        n_sh = max(1, len(chosen_peaks))
        for idx, p in enumerate(chosen_peaks):
            check_cancelled()
            ctx.progress(20.0 + 75.0 * (idx / n_sh), f"Shorts: рендер {idx+1}/{n_sh}...")
            start_s = max(0, p - int(short_dur * 0.35))
            end_s = start_s + short_dur
            out_name = os.path.join(out_dir, f"short_{idx+1:02d}.mp4")
            if chroma:
                ad_at = max(0.5, (p - start_s) - 0.5)
                filter_complex = shorts_ad_overlay_filter(stack, ad_at, ad_dur)
                ctx.log(f"[РЕКЛАМА] {os.path.basename(out_name)}: ролик на {int(ad_at//60)}:{int(ad_at%60):02d}, шортс на паузе, пик после.")
            elif ad_file:
                ad_at = max(1.0, (p - start_s) - 1.0)
                filter_complex = shorts_ad_splice_filter(stack, ad_at)
                ctx.log(f"[РЕКЛАМА] {os.path.basename(out_name)}: ролик на {int(ad_at//60)}:{int(ad_at%60):02d}, пик сразу после.")
            else:
                filter_complex = stack + "[v_out]"

            if ad_file:
                cmd = (
                    [ctx.ffmpeg_bin, "-y", "-ss", str(start_s), "-to", str(end_s), "-i", vid, "-i", ad_file,
                     "-filter_complex", filter_complex, "-map", "[v]", "-map", "[a]"]
                    + video_enc_args(ctx.ffmpeg_bin, "ultrafast", 22, 60)
                    + ["-c:a", "aac", "-b:a", "192k", out_name]
                )
            else:
                cmd = (
                    [ctx.ffmpeg_bin, "-y", "-ss", str(start_s), "-to", str(end_s), "-i", vid,
                     "-filter_complex", filter_complex, "-map", "[v_out]", "-map", "0:a:0"]
                    + video_enc_args(ctx.ffmpeg_bin, "ultrafast", 22, 60)
                    + ["-c:a", "aac", "-b:a", "192k", out_name]
                )
            res = ffmpeg_run(cmd, ctx.ffmpeg_bin, ctx.log)
            if res.returncode != 0:
                ctx.log(f"[ОШИБКА] {os.path.basename(out_name)}: {res.stderr.strip()[-300:]}")
                continue
            if do_shorts_censor:
                clean_wav, muted = mute_audio_data(ctx, out_name, shorts_sw_file)
                if clean_wav and os.path.exists(clean_wav):
                    if muted > 0:
                        tmp_m = out_name + ".muted.mp4"
                        rm = _run_tracked([
                            ctx.ffmpeg_bin, "-y", "-i", out_name, "-i", clean_wav,
                            "-map", "0:v:0", "-map", "1:a:0",
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", tmp_m,
                        ])
                        if rm.returncode == 0:
                            os.replace(tmp_m, out_name)
                    try:
                        os.remove(clean_wav)
                    except Exception:
                        pass

        ctx.progress(100.0, "Shorts: готово")
        ctx.on_info("Готово!", f"Shorts сохранены в:\n{out_dir}")
    except CancelledError:
        ctx.log("[SHORTS] Остановлено пользователем.")
    except Exception as e:
        ctx.log(f"[ОШИБКА] {e}")
        ctx.on_error("Ошибка", str(e))
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
        ctx.on_done()


def run_censor_only_pipeline(ctx: PipelineContext, inp, out, sw_file):
    """Пайплайн вкладки 5 «Цензура»."""
    try:
        ctx.progress(15.0, "Цензура: анализ речи (Whisper)...")
        clean_wav, muted = mute_audio_data(ctx, inp, sw_file)
        if clean_wav:
            ctx.progress(85.0, "Цензура: сборка аудиодорожки...")
            cmd_mux = [
                ctx.ffmpeg_bin, "-y", "-i", inp, "-i", clean_wav,
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-map", "0:v:0", "-map", "1:a:0", "-shortest", out,
            ]
            _run_tracked(cmd_mux)
            if os.path.exists(clean_wav):
                os.remove(clean_wav)
        else:
            shutil.copyfile(inp, out)
        ctx.progress(100.0, "Цензура: готово")
        ctx.log(f"[УСПЕХ] Заглушено матов: {muted}. Файл: {out}")
        ctx.on_info("Готово!", f"Готово!\nЗаглушено слов: {muted}")
    except CancelledError:
        ctx.log("[ЦЕНЗОР] Остановлено пользователем.")
    except Exception as e:
        ctx.log(f"[ОШИБКА] {e}")
        ctx.on_error("Ошибка", str(e))
    finally:
        ctx.on_done()


def run_single_overlay_pipeline(ctx: PipelineContext, vid, out, png, banner_box):
    """Пайплайн вкладки 6 «Баннер»."""
    try:
        ctx.progress(10.0, "Баннер: подготовка PNG...")
        bx, by, bw, bh = banner_box
        real_png = remove_fake_checkerboard_transparency(png, ctx.log)
        vw, vh, _, _, _ = probe_media(ctx.ffmpeg_bin, vid)
        vw, vh = vw or 1920, vh or 1080
        target_w = int(bw * 1.5)
        target_h = int(bh * 1.5)
        cx_pt = bx + bw // 2
        cy_pt = by + bh // 2
        pos_x = max(0, min(vw - target_w, cx_pt - target_w // 2))
        pos_y = max(0, min(vh - target_h, cy_pt - target_h // 2))

        ctx.progress(25.0, "Баннер: рендер видео...")
        filter_complex_str = f"[1:v]scale={target_w}:{target_h}[logo];[0:v][logo]overlay={pos_x}:{pos_y}[v_out]"
        cmd = (
            [ctx.ffmpeg_bin, "-y", "-i", vid, "-i", real_png, "-filter_complex", filter_complex_str,
             "-map", "[v_out]", "-map", "0:a?"]
            + video_enc_args(ctx.ffmpeg_bin, "faster", 20, None)
            + ["-c:a", "copy", out]
        )
        res = ffmpeg_run(cmd, ctx.ffmpeg_bin, ctx.log)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg ошибка:\n{res.stderr.strip()[-300:]}")
        ctx.progress(100.0, "Баннер: готово")
        ctx.log(f"[УСПЕХ] Готово: {out}")
        ctx.on_info("Готово!", f"Баннер закрыт!\n{out}")
    except CancelledError:
        ctx.log("[БАННЕР] Остановлено пользователем.")
    except Exception as e:
        ctx.log(f"[ОШИБКА] {e}")
        ctx.on_error("Ошибка", str(e))
    finally:
        ctx.on_done()


def run_ad_insert_pipeline(ctx: PipelineContext, src, ad, out, at_sec):
    """Пайплайн вкладки 7 «Реклама»."""
    try:
        ctx.progress(15.0, f"Реклама: вставка на {format_time_ms(at_sec)}...")
        ctx.log(f"[РЕКЛАМА] Вставка на {format_time_ms(at_sec)}...")
        insert_ad_at(src, ad, at_sec, out, ctx.ffmpeg_bin, log_callback=ctx.log)
        ad_dur = probe_media(ctx.ffmpeg_bin, ad)[4] or 0.0
        shift_chapters_file(src, out, at_sec, ad_dur, ctx.log)
        ctx.progress(100.0, "Реклама: готово")
        ctx.log(f"[РЕКЛАМА] Готово: {out}")
        ctx.on_info("Готово!", f"Реклама вставлена:\n{out}")
    except CancelledError:
        ctx.log("[РЕКЛАМА] Остановлено пользователем.")
    except Exception as e:
        ctx.log(f"[ОШИБКА] {e}")
        ctx.on_error("Ошибка", str(e))
    finally:
        ctx.on_done()


def run_desc_pipeline(
    ctx: PipelineContext,
    vid,
    out,
    do_yt,
    do_tg,
    do_polls,
    do_thumb,
    key,
    context="",
    open_files=True,
):
    """Пайплайн вкладки 8 «Описание / DeepSeek»."""
    base = os.path.splitext(os.path.abspath(vid))[0]
    tg_out = base + "_тг.txt"
    polls_out = base + "_опросы.txt"
    thumb_out = base + "_превью.txt"

    def show(answer):
        ctx.log("=" * 60)
        for line in (answer or "").splitlines():
            ctx.log(line)
        ctx.log("=" * 60)

    try:
        ctx.progress(15.0, "DeepSeek: расшифровка видео (Whisper)...")
        rows = transcribe_segments(vid, ctx.log)
        made = []
        if do_yt:
            ctx.progress(45.0, "DeepSeek: генерация описания YouTube...")
            show(make_description(vid, out, key, ctx.log, rows=rows))
            made.append(out)
        if do_tg:
            ctx.progress(65.0, "DeepSeek: генерация поста Telegram...")
            show(make_tg_post(vid, tg_out, key, ctx.log, rows=rows, context=context))
            made.append(tg_out)
        if do_polls:
            ctx.progress(80.0, "DeepSeek: генерация опросов...")
            show(make_polls(vid, polls_out, key, ctx.log, rows=rows))
            made.append(polls_out)
        if do_thumb:
            ctx.progress(92.0, "DeepSeek: генерация промпта для превью...")
            show(make_thumb_prompt(vid, thumb_out, key, ctx.log, rows=rows, context=context))
            made.append(thumb_out)

        ctx.progress(100.0, "DeepSeek: готово")
        files = "\n".join(made)
        ctx.on_info("Готово!", f"Сохранено:\n{files}")
        if open_files:
            for p in made:
                try:
                    os.startfile(p)
                except Exception:
                    pass
    except CancelledError:
        ctx.log("[ОПИСАНИЕ] Остановлено пользователем.")
    except Exception as e:
        ctx.log(f"[ОШИБКА] {e}")
        ctx.on_error("Ошибка", str(e))
    finally:
        ctx.on_done()


def run_chat_json_pipeline(
    ctx: PipelineContext,
    jp,
    outp,
    w,
    h,
    fsize,
    fps,
    start_s,
    end_s,
    use_em,
    anim_em,
    outl,
    on_saved=None,
):
    """Пайплайн вкладки 9 «Прозрачный чат из JSON»."""
    try:
        saved = render_transparent_chat_video(
            jp, outp, ctx.ffmpeg_bin,
            width=w, height=h, font_size=fsize, fps=fps,
            start_s=start_s, end_s=end_s,
            use_emotes=use_em, animate_emotes=anim_em, outline=outl,
            log=ctx.log,
            progress_cb=ctx.progress,
        )
        if on_saved:
            on_saved(saved)
        ctx.progress(100.0, "Чат (JSON): готово")
        ctx.on_info("Готово!", f"Прозрачный чат сохранён:\n{saved}")
    except CancelledError:
        ctx.log("[ЧАТ-JSON] Рендер чата остановлен пользователем.")
    except Exception as e:
        err_msg = str(e)
        ctx.log(f"[ЧАТ-JSON] Ошибка: {err_msg}")
        ctx.on_error("Ошибка", err_msg)
    finally:
        ctx.on_done()


def run_thumbnails_pipeline(
    ctx: PipelineContext,
    video_path,
    cam_box,
    out_dir,
    top_k=5,
    cutout_bg=True,
    open_folder=True,
):
    """Пайплайн авто-поиска эмоциональных кадров вебки + вырезки фона PNG для превью."""
    try:
        items = extract_thumbnail_candidates(
            video_path=video_path,
            cam_box=cam_box,
            out_dir=out_dir,
            ffmpeg_bin=ctx.ffmpeg_bin,
            top_k=top_k,
            cutout_bg=cutout_bg,
            log=ctx.log,
            progress_cb=ctx.progress,
        )
        ctx.progress(100.0, f"Превью: готово ({len(items)} кадров)")
        summary = "\n".join(
            f"#{it['index']} · {it['emotion']} ({format_time_hms(it['time_sec'])})"
            for it in items
        )
        ctx.on_info(
            "Заготовки превью готовы!",
            f"Найдено и сохранено кадров: {len(items)}\nПапка: {out_dir}\n\n{summary}",
        )
        if open_folder:
            sheet = items[0].get("sheet_path") if items else ""
            try:
                os.startfile(sheet if (sheet and os.path.exists(sheet)) else out_dir)
            except Exception:
                pass
    except CancelledError:
        ctx.log("[ПРЕВЬЮ/AI] Остановлено пользователем.")
    except Exception as e:
        ctx.log(f"[ПРЕВЬЮ/AI] Ошибка: {e}")
        ctx.on_error("Ошибка поиска превью", str(e))
    finally:
        ctx.on_done()
