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
from concurrent.futures import ThreadPoolExecutor, as_completed
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

from studio import config as _studio_cfg
from studio.config import (
    ROOT_DIR, CONFIG_FILE, LOG_DIR, EMOTE_CACHE_DIR,
    WHISPER_MODEL_NAME, TRANSCRIPT_CACHE_DIR, TEMP_DIR,
    PIL_AVAILABLE, CV2_AVAILABLE, WHISPER_AVAILABLE,
    SAFE_WORDS, DONATION_TRIGGERS, MontageSnapshot,
    open_run_log, prune_run_logs, _config_value, _pick_temp_dir,
    _check_temp_disk_space, _prune_dir, _protect_secret, _unprotect_secret,
    find_system_font, find_default_swears_file, find_default_overlay_image,
    parse_time_str, parse_time_list, format_time_ms, format_time_hms,
    _cache_key, _cache_load, _cache_save, _prune_transcript_cache,
    transcript_cache_stats, clear_transcript_cache,
)
from studio.ffmpeg_ops import (
    _QSV_CACHE, _QSV_PRESETS, _COLOR_VF, _COLOR_ARGS, _SUBPROC_FLAGS,
    _CANCEL_EVENT, _ACTIVE_PROCS_LOCK, _ACTIVE_PROCS, TG_FULL_LIMITS,
    CancelledError, find_ffmpeg, qsv_available, use_qsv,
    video_enc_args, swap_to_cpu, ffmpeg_reason,
    reset_cancel, is_cancelled, check_cancelled, request_cancel,
    _run_tracked, _run_tracked_bytes, _run_quick, _write_concat_list, _ff_path,
    ffmpeg_run, split_video_copy_by_limit, export_full_maps_for_telegram,
    video_has_alpha, extract_frame_pil_fast,
    ad_probe, shorts_ad_overlay_filter, shorts_ad_splice_filter,
    imread_unicode, imwrite_unicode, measure_audio_rms, match_volume_gain,
    probe_media, output_to_source_time, insert_ad_at, media_duration,
    run_ffmpeg_with_progress, _run_ffmpeg_progress,
)
from studio.speech import (
    _SWEAR_ROOT_RE, _WHISPER_MODEL, _WHISPER_LOCK,
    asr_available, active_asr_engine, transcribe_words_wav,
    tinyasr_runtime_available, tinyasr_assets_ready,
    load_user_swears, is_bad_word, find_nearest_silence,
    build_speech_boundary_windows, detect_speech_intervals_vad,
    transcribe_speech_intervals, adjust_cuts_to_speech, extend_cuts_to_speech,
    get_whisper_model, transcribe_range, transcribe_segments,
)
from studio.detectors import (
    _CHAT_HYPE_RE, remove_fake_checkerboard_transparency,
    detect_fonbet_box_single_frame, analyze_chat_hype,
    _extract_dota_kill_events_and_motion, detect_dota_kills,
    detect_maps_kills_parallel, detect_dota_maps, detect_banner_box,
    rapidocr_available,
)
from studio.voice_censor import (
    seamless_censor_runtime_available, gtcrn_model_ready,
    get_gtcrn_denoiser, remove_voice_in_span,
)
from studio.thumbnails import (
    thumbnail_ai_available, thumbnail_models_status,
    extract_thumbnail_candidates,
)
from studio.chat_render import (
    _TWITCH_NICK_PALETTE, MAX_HTTP_BYTES,
    _load_chat_font, _brighten_nick_color, _http_get_bytes, _http_get_json,
    _fetch_third_party_emote_catalog, _decode_emote_frames, _load_emotes_for_comments,
    _prerender_chat_message, _compose_chat_frame,
    render_transparent_chat_preview, render_transparent_chat_video,
)
from studio.clips import (
    CLIP_TITLE_ANIMS, download_top_twitch_clips_ytdlp,
    _rounded_rect_mask, _make_liquid_glass_card_png,
    _clip_title_card_chain, _blur_box_chains, build_clips_compilation,
)
from studio.ai_texts import (
    DEEPSEEK_URL, TG_EXAMPLES, deepseek_chat, deepseek_pick_shorts,
    generate_cuts_report, read_chapters, shift_chapters_file, _fix_chapters,
    make_description, deepseek_find_moments, make_tg_post, make_polls, make_thumb_prompt,
)
from studio.pipelines import (
    PipelineContext,
    deepseek_filter_swears as _pl_deepseek_filter_swears,
    mute_audio_data as _pl_mute_audio_data,
    prepare_intro_clip as _pl_prepare_intro_clip,
    run_montage_pipeline as _pl_run_montage_pipeline,
    run_react_pipeline as _pl_run_react_pipeline,
    run_clips_pipeline as _pl_run_clips_pipeline,
    run_shorts_pipeline as _pl_run_shorts_pipeline,
    run_censor_only_pipeline as _pl_run_censor_only_pipeline,
    run_single_overlay_pipeline as _pl_run_single_overlay_pipeline,
    run_ad_insert_pipeline as _pl_run_ad_insert_pipeline,
    run_desc_pipeline as _pl_run_desc_pipeline,
    run_chat_json_pipeline as _pl_run_chat_json_pipeline,
    run_thumbnails_pipeline as _pl_run_thumbnails_pipeline,
)

if PIL_AVAILABLE:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
if CV2_AVAILABLE:
    import cv2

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
        self.asr_engine_var = tk.StringVar(value="TinyASR (быстрый CPU)")
        asr_combo = ttk.Combobox(
            awake_row, textvariable=self.asr_engine_var, state="readonly", width=22,
            values=["TinyASR (быстрый CPU)", "Whisper (base)"],
        )
        asr_combo.bind("<<ComboboxSelected>>", self._on_asr_combo_change)
        asr_combo.pack(side=tk.RIGHT)
        ttk.Label(awake_row, text="Речь (ASR):").pack(side=tk.RIGHT, padx=(10, 4))
        self.seamless_censor_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            awake_row, text="Бесшовный mute (только голос)",
            variable=self.seamless_censor_var, command=self._on_seamless_toggle,
        ).pack(side=tk.RIGHT, padx=(8, 6))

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
        _studio_cfg.TEMP_DIR = d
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

    def _asr_engine_code(self):
        v = self.asr_engine_var.get() if hasattr(self, "asr_engine_var") else "TinyASR (быстрый CPU)"
        return "whisper" if "Whisper" in str(v) else "tinyasr"

    def _on_asr_combo_change(self, _evt=None):
        code = self._asr_engine_code()
        _studio_cfg.ASR_ENGINE = code
        self.save_settings()
        self.log(f"[СИСТЕМА] Движок распознавания речи (ASR): {self.asr_engine_var.get()}")

    def _on_seamless_toggle(self):
        val = bool(self.seamless_censor_var.get())
        _studio_cfg.SEAMLESS_CENSOR = val
        self.save_settings()
        self.log(f"[СИСТЕМА] Бесшовный mute (GTCRN): {'включён' if val else 'выключен'}")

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
            "asr_engine": self._asr_engine_code(),
            "seamless_censor": bool(self.seamless_censor_var.get()) if hasattr(self, "seamless_censor_var") else True,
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
            "thumb_cam_x": _get("thumb_cam_x", "262"),
            "thumb_cam_y": _get("thumb_cam_y", "780"),
            "thumb_cam_w": _get("thumb_cam_w", "503"),
            "thumb_cam_h": _get("thumb_cam_h", "300"),
            "thumb_count": _get("thumb_count_spin", "5"),
            "thumb_cutout": _get("thumb_cutout_var", True),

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
            saved_asr = str(c.get("asr_engine", "tinyasr") or "tinyasr").strip().lower()
            _studio_cfg.ASR_ENGINE = saved_asr if saved_asr in ("tinyasr", "whisper") else "tinyasr"
            if hasattr(self, "asr_engine_var"):
                self.asr_engine_var.set("Whisper (base)" if _studio_cfg.ASR_ENGINE == "whisper" else "TinyASR (быстрый CPU)")
            _studio_cfg.SEAMLESS_CENSOR = bool(c.get("seamless_censor", True))
            if hasattr(self, "seamless_censor_var"):
                self.seamless_censor_var.set(_studio_cfg.SEAMLESS_CENSOR)
            _set_entry("thumb_cam_x", c.get("thumb_cam_x", c.get("teaser_cam_x", "262")))
            _set_entry("thumb_cam_y", c.get("thumb_cam_y", c.get("teaser_cam_y", "780")))
            _set_entry("thumb_cam_w", c.get("thumb_cam_w", c.get("teaser_cam_w", "503")))
            _set_entry("thumb_cam_h", c.get("thumb_cam_h", c.get("teaser_cam_h", "300")))
            if hasattr(self, "thumb_count_spin"):
                self.thumb_count_spin.set(str(c.get("thumb_count", "5")))
            if hasattr(self, "thumb_cutout_var"):
                self.thumb_cutout_var.set(bool(c.get("thumb_cutout", True)))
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

    def _make_pipeline_ctx(self):
        if not hasattr(self, "_vod_audio_cache"):
            self._vod_audio_cache = {}
        key = ((self.deepseek_key_entry.get().strip() if hasattr(self, "deepseek_key_entry") else "")
               or os.environ.get("DEEPSEEK_API_KEY", "").strip())
        return PipelineContext(
            ffmpeg_bin=self.ffmpeg_bin,
            log=self.log,
            progress=self.set_progress,
            on_info=lambda t, m: self.root.after(0, lambda tt=t, mm=m: messagebox.showinfo(tt, mm)),
            on_error=lambda t, m: self.root.after(0, lambda tt=t, mm=m: messagebox.showerror(tt, mm)),
            on_done=lambda: self.root.after(0, self.set_busy, False),
            deepseek_key=key,
            vod_audio_cache=self._vod_audio_cache,
        )

    def prepare_intro_clip(self, out_path, target_rms=None, src_override=None, ref_video=None, crf=22):
        """Подгоняет своё интро под параметры готового видео, чтобы склейка не развалилась."""
        src = (src_override if src_override is not None else self.custom_intro_entry.get()).strip()
        vid = (ref_video if ref_video is not None else self.cut_input_entry.get()).strip()
        return _pl_prepare_intro_clip(self._make_pipeline_ctx(), src, vid, out_path, target_rms=target_rms, crf=crf)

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
        _pl_run_montage_pipeline(
            self._make_pipeline_ctx(),
            video_path, chat_video_path, output_path, swears_file, png_overlay,
            snap=snap, dry_run=dry_run,
        )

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
        do_chat = self.react_use_chat_var.get() and bool(chat_vid) and os.path.exists(chat_vid)
        do_overlay = self.react_use_overlay_var.get() and bool(png_file) and os.path.exists(png_file)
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

        ctx = self._make_pipeline_ctx()
        self.set_busy(True)
        threading.Thread(
            target=_pl_run_react_pipeline,
            args=(ctx, vid, chat_vid, out, sw_file, png_file, parsed_fragments, max_pause_sec,
                  cut_donations, mode_text, do_chat, do_overlay, do_react_censor, r_chat_box, r_banner_box),
            daemon=True,
        ).start()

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
                    int(self.clips_blur_x_entry.get()), int(self.clips_blur_y_entry.get()),
                    int(self.clips_blur_w_entry.get()), int(self.clips_blur_h_entry.get()),
                ))
            except Exception:
                messagebox.showerror("Ошибка", "Координаты 1-й зоны размытия должны быть числами!"); return
        if do_overlay and getattr(self, "clips_blur2_var", None) and self.clips_blur2_var.get():
            try:
                b2 = (
                    int(self.clips_blur2_x_entry.get()), int(self.clips_blur2_y_entry.get()),
                    int(self.clips_blur2_w_entry.get()), int(self.clips_blur2_h_entry.get()),
                )
                (manual_boxes if manual_boxes else extra_boxes).append(b2)
            except Exception:
                messagebox.showerror("Ошибка", "Координаты 2-й зоны размытия должны быть числами!"); return

        if do_censor and asr_available() and (not sw_file or not os.path.exists(sw_file)):
            messagebox.showerror("Ошибка", "Словарь матов не найден!"); return

        out_dir = os.path.dirname(os.path.abspath(out))
        if out_dir: os.makedirs(out_dir, exist_ok=True)

        ctx = self._make_pipeline_ctx()
        self.set_busy(True)
        threading.Thread(
            target=_pl_run_clips_pipeline,
            args=(ctx, ch, range_code, limit, out, do_titles, title_anim, do_fade,
                  do_censor, sw_file, do_overlay, manual_boxes, extra_boxes, manual_ref),
            daemon=True,
        ).start()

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
            cam1 = (int(self.shorts_cam_x.get()), int(self.shorts_cam_y.get()),
                    int(self.shorts_cam_w.get()), int(self.shorts_cam_h.get()))
            cam2 = (int(self.shorts_cam2_x.get()), int(self.shorts_cam2_y.get()),
                    int(self.shorts_cam2_w.get()), int(self.shorts_cam2_h.get())) if use_cam2 else (0, 0, 0, 0)
        except Exception: messagebox.showerror("Ошибка", "Координаты должны быть числами!"); return

        count = int(self.shorts_count_spin.get()); short_dur = int(self.shorts_dur_slider.get())
        smart_on = getattr(self, "shorts_smart_var", None) is not None and self.shorts_smart_var.get()
        do_shorts_censor_req = self.shorts_censor_var.get() and asr_available()
        shorts_sw_file = self.shorts_swears_entry.get().strip()
        ctx = self._make_pipeline_ctx()
        self.set_busy(True)
        threading.Thread(
            target=_pl_run_shorts_pipeline,
            args=(ctx, vid, out_dir, cam1, cam2, use_cam2, count, short_dur,
                  smart_on, do_shorts_censor_req, shorts_sw_file, ad_file),
            daemon=True,
        ).start()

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
        ctx = self._make_pipeline_ctx()
        self.set_busy(True)
        threading.Thread(target=_pl_run_censor_only_pipeline, args=(ctx, inp, out, sw_file), daemon=True).start()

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
            box = (int(self.single_x_entry.get()), int(self.single_y_entry.get()),
                   int(self.single_w_entry.get()), int(self.single_h_entry.get()))
        except Exception: messagebox.showerror("Ошибка", "Координаты должны быть числами!"); return
        ctx = self._make_pipeline_ctx()
        self.set_busy(True)
        threading.Thread(target=_pl_run_single_overlay_pipeline, args=(ctx, vid, out, png, box), daemon=True).start()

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
        src = self.ad_src_entry.get().strip(); ad = self.ad_file_entry.get().strip(); out = self.ad_out_entry.get().strip()
        if not src or not os.path.exists(src): messagebox.showerror("Ошибка", "Выберите исходное видео!"); return
        if not ad or not os.path.exists(ad): messagebox.showerror("Ошибка", "Выберите рекламный ролик!"); return
        if not out: messagebox.showerror("Ошибка", "Укажите куда сохранить!"); return
        at = parse_time_str(self.ad_time_entry.get())
        if at is None: messagebox.showerror("Ошибка", "Тайминг в формате 01:00.5 или 60.5"); return
        out_dir = os.path.dirname(os.path.abspath(out))
        if out_dir: os.makedirs(out_dir, exist_ok=True)
        ctx = self._make_pipeline_ctx()
        self.set_busy(True)
        threading.Thread(target=_pl_run_ad_insert_pipeline, args=(ctx, src, ad, out, at), daemon=True).start()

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

        th_box = ttk.LabelFrame(self.tab_desc, text=" 4. Эмоции вебки + вырезка фона PNG для превью ", padding="8")
        th_box.pack(fill=tk.X, pady=4)
        th_r1 = ttk.Frame(th_box); th_r1.pack(fill=tk.X, pady=2)
        ttk.Button(th_r1, text="🔍 Указать вебку", command=self.open_thumb_cam_selector).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(th_r1, text="X:").pack(side=tk.LEFT); self.thumb_cam_x = ttk.Entry(th_r1, width=5); self.thumb_cam_x.insert(0, "262"); self.thumb_cam_x.pack(side=tk.LEFT, padx=2)
        ttk.Label(th_r1, text="Y:").pack(side=tk.LEFT); self.thumb_cam_y = ttk.Entry(th_r1, width=5); self.thumb_cam_y.insert(0, "780"); self.thumb_cam_y.pack(side=tk.LEFT, padx=2)
        ttk.Label(th_r1, text="W:").pack(side=tk.LEFT); self.thumb_cam_w = ttk.Entry(th_r1, width=5); self.thumb_cam_w.insert(0, "503"); self.thumb_cam_w.pack(side=tk.LEFT, padx=2)
        ttk.Label(th_r1, text="H:").pack(side=tk.LEFT); self.thumb_cam_h = ttk.Entry(th_r1, width=5); self.thumb_cam_h.insert(0, "300"); self.thumb_cam_h.pack(side=tk.LEFT, padx=2)
        ttk.Label(th_r1, text="Кадров:").pack(side=tk.LEFT, padx=(10, 2))
        self.thumb_count_spin = ttk.Spinbox(th_r1, from_=1, to=12, width=4); self.thumb_count_spin.set(5); self.thumb_count_spin.pack(side=tk.LEFT, padx=2)
        self.thumb_cutout_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(th_r1, text="Вырезать фон (PNG)", variable=self.thumb_cutout_var).pack(side=tk.LEFT, padx=(10, 0))
        self.btn_run_thumbs = ttk.Button(th_box, text="📸 НАЙТИ ЛУЧШИЕ ЭМОЦИИ И ВЫРЕЗАТЬ В PNG", command=self.start_thumbnails_pipeline)
        self.btn_run_thumbs.pack(fill=tk.X, pady=(6, 0), ipady=4)

    def open_thumb_cam_selector(self):
        vp = self.desc_video_entry.get().strip() or self.cut_input_entry.get().strip()
        if not vp or not os.path.exists(vp):
            messagebox.showerror("Ошибка", "Сначала выберите видео!"); return
        def _on_pick(ux, uy, uw, uh, _fw, _fh):
            if uw > 30 and uh > 30:
                for ent, val in ((self.thumb_cam_x, ux), (self.thumb_cam_y, uy), (self.thumb_cam_w, uw), (self.thumb_cam_h, uh)):
                    ent.delete(0, tk.END); ent.insert(0, str(val))
                self.save_settings()
        self.open_tk_roi_selector(vp, "Область вебки для превью", on_select=_on_pick)

    def start_thumbnails_pipeline(self):
        self.save_settings()
        vid = self.desc_video_entry.get().strip() or self.cut_input_entry.get().strip()
        if not vid or not os.path.exists(vid):
            messagebox.showerror("Ошибка", "Выберите видео!"); return
        try:
            box = (int(self.thumb_cam_x.get()), int(self.thumb_cam_y.get()),
                   int(self.thumb_cam_w.get()), int(self.thumb_cam_h.get()))
            top_k = max(1, min(12, int(self.thumb_count_spin.get())))
        except Exception:
            messagebox.showerror("Ошибка", "Координаты и число кадров должны быть числами!"); return
        out_dir = os.path.splitext(os.path.abspath(vid))[0] + "_превью_кадры"
        ctx = self._make_pipeline_ctx()
        self.set_busy(True)
        threading.Thread(
            target=_pl_run_thumbnails_pipeline,
            args=(ctx, vid, box, out_dir, top_k, bool(self.thumb_cutout_var.get()), True),
            daemon=True,
        ).start()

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
        vid = self.desc_video_entry.get().strip(); out = self.desc_out_entry.get().strip()
        do_yt = self.desc_do_yt.get(); do_tg = self.desc_do_tg.get()
        do_polls = self.desc_do_polls.get()
        do_thumb = self.desc_do_thumb.get() if hasattr(self, "desc_do_thumb") else False
        if not vid or not os.path.exists(vid): messagebox.showerror("Ошибка", "Выберите готовый ролик!"); return
        if not (do_yt or do_tg or do_polls or do_thumb): messagebox.showerror("Ошибка", "Отметь хотя бы один пункт — что генерировать"); return
        if do_yt and not out: messagebox.showerror("Ошибка", "Укажите куда сохранить описание!"); return
        if not asr_available(): messagebox.showerror("Ошибка", "Ни TinyASR, ни faster-whisper не установлены — расшифровать нечем"); return
        key = (self.deepseek_key_entry.get().strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip())
        if not key: messagebox.showerror("Ошибка", "Впиши API-ключ DeepSeek или задай DEEPSEEK_API_KEY"); return
        if out:
            out_dir = os.path.dirname(os.path.abspath(out))
            if out_dir: os.makedirs(out_dir, exist_ok=True)
        context = self.desc_context_entry.get().strip() if hasattr(self, "desc_context_entry") else ""
        ctx = self._make_pipeline_ctx()
        self.set_busy(True)
        threading.Thread(
            target=_pl_run_desc_pipeline,
            args=(ctx, vid, out, do_yt, do_tg, do_polls, do_thumb, key, context, True),
            daemon=True,
        ).start()

    # ---------------- УМНЫЙ ЦЕНЗОР WHISPER ----------------
    def _deepseek_filter_swears(self, words, candidates, limit=1000):
        key = ((self.deepseek_key_entry.get().strip() if hasattr(self, "deepseek_key_entry") else "")
               or os.environ.get("DEEPSEEK_API_KEY", "").strip())
        return _pl_deepseek_filter_swears(words, candidates, key, self.log, limit=limit)

    def mute_audio_data(self, video_path, swear_file_path):
        return _pl_mute_audio_data(self._make_pipeline_ctx(), video_path, swear_file_path)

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
        jp = self.chat_json_in_entry.get().strip(); outp = self.chat_json_out_entry.get().strip()
        if not jp or not os.path.exists(jp): messagebox.showerror("Ошибка", "Выберите JSON чата!"); return
        if not outp: messagebox.showerror("Ошибка", "Укажите путь сохранения (.mov или .webm)!"); return
        if not PIL_AVAILABLE: messagebox.showerror("Ошибка", "Pillow (PIL) не установлен!"); return
        try:
            w = max(160, int(self.chat_json_w_entry.get()) & ~1)
            h = max(160, int(self.chat_json_h_entry.get()) & ~1)
            fsize = max(10, int(self.chat_json_font_entry.get()))
            fps = int(self.chat_json_fps_var.get())
        except Exception:
            messagebox.showerror("Ошибка", "Ширина, высота, шрифт и FPS должны быть числами!"); return

        start_s = parse_time_str(self.chat_json_start_entry.get()) or 0.0
        end_s = parse_time_str(self.chat_json_end_entry.get())
        use_em = self.chat_json_emotes_var.get(); anim_em = self.chat_json_anim_var.get()
        outl = self.chat_json_outline_var.get(); autofill = self.chat_json_autofill_var.get()
        out_dir = os.path.dirname(os.path.abspath(outp))
        if out_dir: os.makedirs(out_dir, exist_ok=True)
        self.save_settings()
        ctx = self._make_pipeline_ctx()
        self.set_busy(True)

        def _on_saved(saved):
            if autofill and hasattr(self, "cut_chat_vid_entry"):
                def _fill():
                    self.cut_chat_vid_entry.delete(0, tk.END)
                    self.cut_chat_vid_entry.insert(0, os.path.normpath(saved))
                    if hasattr(self, "use_chat_var"):
                        self.use_chat_var.set(True)
                    self.save_settings()
                self.root.after(0, _fill)

        threading.Thread(
            target=_pl_run_chat_json_pipeline,
            args=(ctx, jp, outp, w, h, fsize, fps, start_s, end_s, use_em, anim_em, outl, _on_saved),
            daemon=True,
        ).start()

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