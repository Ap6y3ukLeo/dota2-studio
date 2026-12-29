#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Headless-режим Dota 2 Studio.

Зачем: GUI требует кликов, а долгий монтаж нельзя запустить по расписанию,
перезапустить после падения или проверить автоматически. Этот файл даёт
те же пайплайны из командной строки, пишет лог в logs/ и отдаёт результат
в JSON — чтобы DSH (или bat-файл, или планировщик) мог ими управлять.

Команды:
    doctor   — проверка окружения: ffmpeg, QSV, whisper, диск, ключ, шрифты
    montage  — монтаж матча/серии (вкладка 1)
    cache    — сколько занимает кэш расшифровок и очистка

Примеры:
    python vod_cutter_cli.py doctor
    python vod_cutter_cli.py doctor --json --check-api

    python vod_cutter_cli.py montage --dry-run ^
        --input "D:\\vods\\stream.mp4" --output "D:\\out\\final.mp4" --minutes 48

    python vod_cutter_cli.py montage ^
        --input "D:\\vods\\stream.mp4" --output "D:\\out\\final.mp4" ^
        --series series ^
        --map 00:03:47-01:24:33 --map 01:27:36-02:29:20 ^
        --no-smart-fill --no-censor

Коды выхода:
    0 — успех
    1 — doctor нашёл критические проблемы
    2 — неверные аргументы
    3 — не прошла проверка входных данных
    4 — пайплайн упал
    130 — прервано (Ctrl+C)
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

EXIT_OK = 0
EXIT_DOCTOR_FAIL = 1
EXIT_USAGE = 2
EXIT_VALIDATION = 3
EXIT_RUNTIME = 4
EXIT_INTERRUPTED = 130

MIN_MINUTES, MAX_MINUTES = 20, 180
OK, WARN, FAIL = "ok", "warn", "fail"


# ---------------------------------------------------------------- инфраструктура

def _core():
    """Импортирует vod_cutter_gui как библиотеку (модуль не запускает GUI при импорте)."""
    _ensure_store_python_site()
    import vod_cutter_gui
    return vod_cutter_gui


def _ensure_store_python_site():
    """Python из Microsoft Store хранит пакеты в LocalCache пакета.

    При запуске из чужого процесса (агент, служба, планировщик) привязка к пакету
    теряется и numpy/scipy «пропадают». Добавляем этот путь в sys.path вручную.
    """
    try:
        import glob
        base = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Packages")
        if not os.path.isdir(base):
            return
        ver = f"Python{sys.version_info.major}{sys.version_info.minor}"
        pattern = os.path.join(base, "PythonSoftwareFoundation.Python.3.*",
                               "LocalCache", "local-packages", ver, "site-packages")
        for path in glob.glob(pattern):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.append(path)
    except Exception:
        pass


def _setup_stdout():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _run(cmd, timeout=30):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
    except FileNotFoundError:
        return None
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, -1, "", "timeout")
    except OSError:
        return None


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------- doctor

def _collect_doctor_checks(core, config_path, quick=False, check_api=False):
    checks = []
    env = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    }

    def add(name, status, detail, hint=""):
        checks.append({"name": name, "status": status, "detail": detail, "hint": hint})

    # Python
    need = (3, 10)
    add("Python", OK if sys.version_info >= need else FAIL,
        env["python"], "" if sys.version_info >= need else "Нужен Python 3.10 или новее")

    # ffmpeg
    ff = None
    try:
        ff = core.find_ffmpeg()
        res = _run([ff, "-hide_banner", "-version"], timeout=15)
        if res is None or res.returncode != 0:
            add("ffmpeg", FAIL, f"не запускается: {ff}",
                "Положите ffmpeg.exe рядом со скриптом или добавьте его в PATH")
        else:
            first = (res.stdout or "").splitlines()[0] if res.stdout else ""
            m = re.search(r"ffmpeg version (\S+)", first)
            ver = m.group(1) if m else first[:60]
            add("ffmpeg", OK, f"{ver} — {ff}")
    except Exception as e:
        add("ffmpeg", FAIL, f"ошибка проверки: {e}", "Положите ffmpeg.exe рядом со скриптом")

    # энкодеры
    if ff:
        res = _run([ff, "-hide_banner", "-encoders"], timeout=30)
        text = (res.stdout or "") if res else ""
        has_x264 = " libx264 " in text
        has_qsv = " h264_qsv " in text
        add("Кодек libx264", OK if has_x264 else FAIL,
            "есть" if has_x264 else "нет в сборке ffmpeg",
            "" if has_x264 else "Нужна сборка ffmpeg с libx264 (обычная full build подходит)")
        add("Кодек h264_qsv", OK if has_qsv else WARN,
            "есть" if has_qsv else "нет в сборке ffmpeg",
            "" if has_qsv else "Рендер пойдёт на CPU — это нормально, просто медленнее")

    # QSV на железе
    if ff and not quick:
        try:
            ok_qsv = core.qsv_available(ff)
            add("Intel QSV", OK if ok_qsv else WARN,
                "работает — рендер на GPU" if ok_qsv else "недоступен — рендер на CPU",
                "" if ok_qsv else "Не Intel GPU, нет драйвера или отключено DOTA2STUDIO_NO_GPU=1")
        except Exception as e:
            add("Intel QSV", WARN, f"проверка не удалась: {e}", "Рендер пойдёт на CPU")
    elif quick:
        add("Intel QSV", WARN, "пропущено (--quick)", "")

    # OpenCV
    add("OpenCV (cv2)", OK if getattr(core, "CV2_AVAILABLE", False) else WARN,
        "есть" if getattr(core, "CV2_AVAILABLE", False) else "не установлен",
        "" if getattr(core, "CV2_AVAILABLE", False) else
        "Без cv2 не работают детектор убийств и поиск баннера: pip install opencv-python")

    # whisper
    has_whisper = getattr(core, "WHISPER_AVAILABLE", False)
    wdetail = "не установлен"
    if has_whisper:
        wdetail = "есть"
        if not quick:
            try:
                import faster_whisper
                wdetail = f"есть, версия {getattr(faster_whisper, '__version__', '?')}"
            except Exception:
                pass
            try:
                import torch
                if torch.cuda.is_available():
                    wdetail += ", CUDA доступна"
            except Exception:
                wdetail += ", только CPU"
    add("faster-whisper", OK if has_whisper else WARN, wdetail,
        "" if has_whisper else
        "Без него не работают цензура, умный добор и описания: pip install faster-whisper")

    # модели whisper
    if has_whisper:
        try:
            hf = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
            hub = os.path.join(hf, "hub")
            models = sorted(
                d.split("faster-whisper-")[-1]
                for d in os.listdir(hub)
                if d.startswith("models--Systran--faster-whisper-")
            ) if os.path.isdir(hub) else []
            if models:
                add("Модели whisper", OK, "скачаны: " + ", ".join(models))
            else:
                add("Модели whisper", WARN, "моделей в кэше нет",
                    "Первая расшифровка скачает base (~75 МБ) — нужен интернет")
        except Exception as e:
            add("Модели whisper", WARN, f"не удалось посмотреть кэш: {e}")

    # TinyASR (Telegram)
    try:
        has_tiny_rt = core.tinyasr_runtime_available()
        has_tiny_assets = core.tinyasr_assets_ready()
        active_eng = core.active_asr_engine()
        if has_tiny_rt and has_tiny_assets:
            add("TinyASR (Telegram)", OK, f"есть (en-ru-uk.tzf + wasmtime), активный ASR: {active_eng}")
        elif has_tiny_rt:
            add("TinyASR (Telegram)", OK, f"wasmtime есть (модель ~35 МБ скачается при первом запуске), активный ASR: {active_eng}")
        else:
            add("TinyASR (Telegram)", WARN, f"wasmtime не установлен, активный ASR: {active_eng}",
                "Для ускорения речи на CPU: .venv\\Scripts\\pip.exe install wasmtime")
    except Exception as e:
        add("TinyASR (Telegram)", WARN, f"проверка не удалась: {e}")

    # Бесшовная цензура (GTCRN) / RapidOCR / Превью AI
    try:
        has_gtcrn_rt = core.seamless_censor_runtime_available()
        add("Бесшовная цензура (GTCRN)", OK if has_gtcrn_rt else WARN,
            "есть (sherpa-onnx + gtcrn_simple.onnx)" if (has_gtcrn_rt and core.gtcrn_model_ready()) else
            ("sherpa-onnx есть (модель 0.5 МБ скачается автоматически)" if has_gtcrn_rt else "не установлен"),
            "" if has_gtcrn_rt else "pip install sherpa-onnx")
        has_ocr = core.rapidocr_available()
        add("RapidOCR (счёт/таймер)", OK if has_ocr else WARN,
            "есть (ONNX CPU — CV+OCR v4 активен)" if has_ocr else "не установлен",
            "" if has_ocr else "pip install rapidocr-onnxruntime")
        has_th = core.thumbnail_ai_available()
        th_st = core.thumbnail_models_status() if has_th else {}
        loaded_th = [k for k, ok in th_st.items() if ok]
        add("Превью AI (эмоции + PNG)", OK if has_th else WARN,
            f"есть (кэш моделей: {', '.join(loaded_th) or 'скачаются при первом запуске'})" if has_th else "нет onnxruntime/FaceDetectorYN")
    except Exception as e:
        add("AI-модули (GTCRN/OCR/Превью)", WARN, f"ошибка проверки: {e}")

    # кэш расшифровок
    try:
        n_files, n_bytes = core.transcript_cache_stats()
        add("Кэш расшифровок", OK, f"{n_files} файлов, {n_bytes / 1024 / 1024:.1f} МБ",
            "" if n_files else "Пока пусто — заполнится при первом описании или умном доборе")
    except Exception as e:
        add("Кэш расшифровок", WARN, f"не удалось посчитать: {e}")

    # временная папка и диск
    temp_dir = getattr(core, "TEMP_DIR", tempfile.gettempdir())
    try:
        probe = os.path.join(temp_dir, f".probe_cli_{os.getpid()}")
        with open(probe, "w", encoding="utf-8") as pf:
            pf.write("ok")
        os.remove(probe)
        free_gb = shutil.disk_usage(temp_dir).free / (1024 ** 3)
        status = OK if free_gb >= 20 else WARN
        add("Временная папка", status, f"{temp_dir} — свободно {free_gb:.1f} ГБ",
            "" if free_gb >= 20 else "Меньше 20 ГБ: рендер длинного VOD может не влезть")
    except Exception as e:
        add("Временная папка", FAIL, f"{temp_dir} недоступна: {e}",
            "Выберите другую папку в GUI или задайте DOTA2STUDIO_TEMP")

    # конфиг
    cfg = {}
    try:
        cfg = _load_json(config_path)
        add("Конфиг", OK, f"{config_path} ({len(cfg)} параметров)")
    except FileNotFoundError:
        add("Конфиг", WARN, f"{config_path} ещё не создан",
            "Запустите GUI один раз или передайте --config")
    except Exception as e:
        add("Конфиг", FAIL, f"{config_path} не читается: {e}", "Проверьте JSON")

    # ключ DeepSeek (поддержка как открытого, так и зашифрованного через Windows DPAPI)
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    source = "переменная окружения"
    key_encrypted = False
    if not key:
        raw_k = str(cfg.get("deepseek_key", "") or "").strip()
        key_encrypted = raw_k.startswith("dpapi:")
        key = core._unprotect_secret(raw_k) if hasattr(core, "_unprotect_secret") else raw_k
        source = "studio_config.json (DPAPI)" if key_encrypted else "studio_config.json"
    if key:
        add("Ключ DeepSeek", OK, f"задан ({source}, {key[:5]}…{key[-2:]})")
        if source == "studio_config.json":
            add("Хранение ключа", WARN, "ключ лежит открытым текстом в studio_config.json",
                "Пересохраните настройки в GUI (зашифруется через Windows DPAPI) или задайте DEEPSEEK_API_KEY")
        if check_api:
            detail, status = _probe_deepseek_api(key)
            add("DeepSeek API", status, detail,
                "" if status == OK else "Проверьте ключ и баланс на platform.deepseek.com")
    else:
        add("Ключ DeepSeek", WARN, "не задан",
            "Без ключа не работают умный добор, описания и посты: задайте DEEPSEEK_API_KEY")

    # шрифт для титров
    try:
        font = core.find_system_font()
        shown = str(font or "не найден").replace("\\:", ":")
        add("Шрифт для титров", OK if font else WARN, shown,
            "" if font else "Титры в сборнике клипов могут не отрисоваться")
    except Exception as e:
        add("Шрифт для титров", WARN, f"ошибка проверки: {e}")

    # yt-dlp
    try:
        import importlib.util
        add("yt-dlp", OK if importlib.util.find_spec("yt_dlp") else WARN,
            "есть" if importlib.util.find_spec("yt_dlp") else "не установлен",
            "" if importlib.util.find_spec("yt_dlp") else "Нужен только для вкладки клипов Twitch")
    except Exception:
        pass

    return checks


def _probe_deepseek_api(key):
    req = urllib.request.Request(
        "https://api.deepseek.com/models",
        headers={"Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return f"ключ рабочий (HTTP {resp.status})", OK
    except urllib.error.HTTPError as e:
        if e.code == 401:
            return "неверный ключ (401)", FAIL
        if e.code == 402:
            return "нет баланса (402)", FAIL
        return f"HTTP {e.code}", WARN
    except Exception as e:
        return f"нет связи: {e}", WARN


def cmd_doctor(args):
    _setup_stdout()
    config_path = os.path.abspath(args.config) if args.config else os.path.join(HERE, "studio_config.json")
    try:
        core = _core()
    except Exception as e:
        print(f"[FAIL] Не удалось загрузить vod_cutter_gui: {e}")
        print("       Похоже, не установлены зависимости: pip install -r requirements.txt")
        return EXIT_DOCTOR_FAIL

    checks = _collect_doctor_checks(core, config_path, quick=args.quick, check_api=args.check_api)
    summary = {
        "ok": sum(1 for c in checks if c["status"] == OK),
        "warn": sum(1 for c in checks if c["status"] == WARN),
        "fail": sum(1 for c in checks if c["status"] == FAIL),
    }
    failed = summary["fail"] > 0

    if args.json:
        _dump_json({"ok": not failed, "command": "doctor", "config": config_path,
                    "checks": checks, "summary": summary})
        return EXIT_DOCTOR_FAIL if failed else EXIT_OK

    labels = {OK: "[OK]  ", WARN: "[WARN]", FAIL: "[FAIL]"}
    print("Dota 2 Studio — проверка окружения")
    print(f"Конфиг: {config_path}")
    print("-" * 70)
    for c in checks:
        print(f"{labels[c['status']]} {c['name']}: {c['detail']}")
        if c["hint"]:
            print(f"       → {c['hint']}")
    print("-" * 70)
    print(f"Итог: {summary['ok']} ок, {summary['warn']} предупреждений, {summary['fail']} ошибок")
    if failed:
        print("Критические проблемы нужно исправить до запуска монтажа.")
    return EXIT_DOCTOR_FAIL if failed else EXIT_OK


# --------------------------------------------------------------------- montage

def _parse_time(core, text):
    return core.parse_time_str(str(text or "").strip())


def _parse_map_arg(core, spec):
    """"00:03:47-01:24:33" -> (start, end) в секундах."""
    m = re.match(r"^\s*(.+?)\s*[-–—]\s*(.+?)\s*$", spec)
    if not m:
        raise ValueError(f"не разобрал диапазон «{spec}», нужно START-END, например 00:03:47-01:24:33")
    s = _parse_time(core, m.group(1))
    e = _parse_time(core, m.group(2))
    if s is None or e is None:
        raise ValueError(f"не разобрал время в «{spec}», формат ЧЧ:ММ:СС или ММ:СС")
    if e <= s:
        raise ValueError(f"конец раньше начала в «{spec}»")
    return s, e


def _maps_from_config(core, cfg):
    """Повторяет get_parsed_maps(), но без виджетов."""
    if str(cfg.get("series_mode", "series")) == "single":
        s = _parse_time(core, cfg.get("start_time", "00:00:00")) or 0.0
        e = _parse_time(core, cfg.get("end_time", ""))
        return [(1, s, e)]
    out = []
    for i in range(1, 6):
        s = _parse_time(core, cfg.get(f"m{i}_s", ""))
        e = _parse_time(core, cfg.get(f"m{i}_e", ""))
        if s is not None and e is not None and e > s:
            out.append((i, s, e))
    return out


def _hm(sec):
    sec = max(0, int(sec or 0))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def _apply_overrides(core, cfg, args, errors, warns):
    """Накладывает аргументы CLI на копию конфига. Возвращает вход/выход/чат."""
    inp = (args.input or str(cfg.get("cut_input", "") or "")).strip()
    out = (args.output or str(cfg.get("cut_output", "") or "")).strip()
    chat = args.chat_video if args.chat_video is not None else str(cfg.get("cut_chat_vid", "") or "").strip()

    # хронометраж
    if args.minutes is not None:
        if not (MIN_MINUTES <= args.minutes <= MAX_MINUTES):
            errors.append(f"--minutes должно быть от {MIN_MINUTES} до {MAX_MINUTES}")
        else:
            cfg["cut_duration"] = float(args.minutes)

    # флаги: None значит «как в конфиге»
    flag_map = [
        ("censor", "censor_after_cut"),
        ("smart_fill", "smart_fill"),
        ("overlay", "use_overlay"),
        ("kills", "keep_kills"),
        ("teaser", "keep_teaser"),
        ("intro", "keep_intro"),
        ("outro", "keep_outro"),
        ("smooth", "smooth_cuts"),
        ("custom_intro", "custom_intro"),
    ]
    for arg_name, cfg_key in flag_map:
        value = getattr(args, arg_name, None)
        if value is not None:
            cfg[cfg_key] = bool(value)

    # карты
    if args.map:
        if str(args.series or "series") == "single":
            warns.append("--map задан — переключаюсь в режим серии")
        cfg["series_mode"] = "series"
        if len(args.map) > 5:
            errors.append("в серии максимум 5 карт")
        try:
            parsed = [_parse_map_arg(core, s) for s in args.map[:5]]
        except ValueError as e:
            errors.append(str(e))
            parsed = []
        for i in range(1, 6):
            if i <= len(parsed):
                cfg[f"m{i}_s"] = _hm(parsed[i - 1][0])
                cfg[f"m{i}_e"] = _hm(parsed[i - 1][1])
            else:
                cfg[f"m{i}_s"] = ""
                cfg[f"m{i}_e"] = ""
    elif args.start is not None or args.end is not None:
        cfg["series_mode"] = "single"
        if args.start is not None:
            if _parse_time(core, args.start) is None:
                errors.append(f"не разобрал --start «{args.start}»")
            else:
                cfg["start_time"] = args.start
        if args.end is not None:
            if _parse_time(core, args.end) is None:
                errors.append(f"не разобрал --end «{args.end}»")
            else:
                cfg["end_time"] = args.end
    elif args.series:
        cfg["series_mode"] = args.series

    # драфт по картам
    if args.draft:
        try:
            parts = [float(x.strip().replace(",", ".")) for x in args.draft.split(",") if x.strip()]
            if not parts:
                raise ValueError
            while len(parts) < 5:
                parts.append(parts[-1])
            cfg["draft_min"] = [str(p) for p in parts[:5]]
        except ValueError:
            errors.append("--draft: нужно 1-5 чисел через запятую, например 9,9,9,1.5,1.5")

    # оверлей
    if args.overlay_file:
        cfg["overlay_file"] = args.overlay_file
        if args.overlay is None:
            cfg["use_overlay"] = True

    # реклама в монтаже (поддерживаются несколько таймингов через запятую)
    if args.ad_file:
        cfg["ad_cut_on"] = True
        cfg["ad_cut_file"] = args.ad_file
        if args.ad_at:
            parts = [p.strip() for p in str(args.ad_at).split(",") if p.strip()]
            if not parts or any(_parse_time(core, p) is None for p in parts):
                errors.append(f"не разобрал --ad-at «{args.ad_at}», нужно 01:00 или 01:00, 25:00")
            else:
                cfg["ad_cut_time"] = args.ad_at

    # своё интро
    if args.custom_intro_file:
        cfg["custom_intro_file"] = args.custom_intro_file
        if args.custom_intro is None:
            cfg["custom_intro"] = True

    if args.audio_delay is not None:
        cfg["audio_delay"] = str(args.audio_delay)

    return inp, out, chat


def _validate(core, cfg, inp, out, chat, ff, errors, warns):
    if not inp:
        errors.append("не указан исходный VOD (--input)")
    elif not os.path.isfile(inp):
        errors.append(f"исходный VOD не найден: {inp}")
    elif os.path.getsize(inp) < 1024:
        errors.append(f"исходный файл подозрительно мал: {inp}")

    if not out:
        errors.append("не указан путь сохранения (--output)")
    else:
        if inp and os.path.abspath(out) == os.path.abspath(inp):
            errors.append("выходной файл совпадает с исходным")
        parent = os.path.dirname(os.path.abspath(out))
        try:
            os.makedirs(parent, exist_ok=True)
        except Exception as e:
            errors.append(f"не создать папку для результата {parent}: {e}")

    if chat and not os.path.isfile(chat):
        errors.append(f"видео чата не найдено: {chat}")

    if bool(cfg.get("censor_after_cut", True)):
        sw = str(cfg.get("swears_file", "") or "")
        if not sw or not os.path.isfile(sw):
            errors.append("включена цензура, но не найден словарь матов (swears_file)")

    if bool(cfg.get("use_overlay")):
        png = str(cfg.get("overlay_file", "") or "")
        if png and not os.path.isfile(png):
            errors.append(f"PNG для оверлея не найден: {png}")

    if bool(cfg.get("custom_intro")):
        ci = str(cfg.get("custom_intro_file", "") or "")
        if not ci or not os.path.isfile(ci):
            errors.append(f"файл своего интро не найден: {ci}")

    if bool(cfg.get("ad_cut_on")):
        ad = str(cfg.get("ad_cut_file", "") or "")
        if not ad or not os.path.isfile(ad):
            errors.append(f"рекламный ролик не найден: {ad}")
        ad_parts = [p.strip() for p in str(cfg.get("ad_cut_time", "01:00")).split(",") if p.strip()]
        if not ad_parts or any(_parse_time(core, p) is None for p in ad_parts):
            errors.append("время вставки рекламы не разбирается (ad_cut_time)")

    maps = _maps_from_config(core, cfg)
    if maps:
        for _, s, e in maps:
            if e is not None and e <= s:
                errors.append("конец карты раньше начала")
    else:
        warns.append("карты не заданы — будет взят весь файл как одна карта")

    if ff and _run([ff, "-hide_banner", "-version"], timeout=15) is None:
        errors.append(f"ffmpeg не запускается: {ff}")


def _plan_dict(core, cfg, inp, out, chat, ff):
    maps = _maps_from_config(core, cfg)
    raw_sec = sum(max(0.0, e - s) for _, s, e in maps if e is not None)
    w = h = fps = dur = None
    try:
        w, h, fps, has_audio, dur = core.probe_media(ff, inp) if ff and inp and os.path.isfile(inp) else (None, None, None, False, None)
    except Exception:
        pass
    return {
        "input": inp,
        "chat": chat or None,
        "output": out,
        "mode": str(cfg.get("series_mode", "series")),
        "minutes": float(cfg.get("cut_duration", 120) or 120),
        "maps": [{"index": i, "start": _hm(s), "end": _hm(e) if e is not None else None} for i, s, e in maps],
        "maps_raw_sec": round(raw_sec, 1),
        "options": {
            "censor": bool(cfg.get("censor_after_cut")),
            "smart_fill": bool(cfg.get("smart_fill")),
            "overlay": bool(cfg.get("use_overlay")),
            "kills": bool(cfg.get("keep_kills")),
            "teaser": bool(cfg.get("keep_teaser")),
            "draft": bool(cfg.get("keep_intro")),
            "outro": bool(cfg.get("keep_outro")),
            "smooth": bool(cfg.get("smooth_cuts")),
        },
        "ad": {"on": bool(cfg.get("ad_cut_on")), "file": cfg.get("ad_cut_file"),
               "at": cfg.get("ad_cut_time")},
        "custom_intro": {"on": bool(cfg.get("custom_intro")), "file": cfg.get("custom_intro_file")},
        "media": {"duration_sec": dur, "width": w, "height": h, "fps": fps},
        "ffmpeg": ff,
        "qsv": bool(getattr(core, "use_qsv")(ff)) if ff else False,
    }


def _print_plan(plan, warns):
    m = plan["media"]
    print("Dota 2 Studio — план монтажа")
    print(f"Вход:      {plan['input']}")
    if plan["chat"]:
        print(f"Чат:       {plan['chat']}")
    print(f"Выход:     {plan['output']}")
    if m.get("duration_sec"):
        print(f"Исходник:  {_hm(m['duration_sec'])} ({m.get('width')}x{m.get('height')}, {m.get('fps')} fps)")
    print(f"Режим:     {plan['mode']}")
    if plan["maps"]:
        print(f"Карты ({len(plan['maps'])}):")
        for item in plan["maps"]:
            print(f"  {item['index']}) {item['start']} – {item['end'] or 'конец файла'}")
    else:
        print("Карты:     не заданы, будет весь файл")
    raw = plan.get("maps_raw_sec", 0)
    if raw > 0:
        print(f"Сжатие:    исходные карты {raw / 60:.1f} мин → {plan['minutes']:.0f} мин "
              f"(коэффициент {plan['minutes'] * 60 / raw:.2f})")
    else:
        print(f"Хронометраж: {plan['minutes']:.0f} мин")
    o = plan["options"]
    print("Опции:     " + ", ".join([
        f"цензура={'да' if o['censor'] else 'нет'}",
        f"добор={'да' if o['smart_fill'] else 'нет'}",
        f"килы={'да' if o['kills'] else 'нет'}",
        f"тизер={'да' if o['teaser'] else 'нет'}",
        f"драфт={'да' if o['draft'] else 'нет'}",
        f"аутро={'да' if o['outro'] else 'нет'}",
        f"оверлей={'да' if o['overlay'] else 'нет'}",
        f"сглаживание={'да' if o['smooth'] else 'нет'}",
    ]))
    ad = plan["ad"]
    ci = plan["custom_intro"]
    print(f"Реклама:   {'да, ' + str(ad['file']) + ' на ' + str(ad['at']) if ad['on'] else 'нет'}"
          f" | Своё интро: {'да' if ci['on'] else 'нет'}")
    print(f"ffmpeg:    {plan['ffmpeg']} | QSV: {'да' if plan['qsv'] else 'нет'}")
    for w in warns:
        print(f"[WARN] {w}")


def cmd_montage(args):
    _setup_stdout()
    core = _core()
    config_path = os.path.abspath(args.config) if args.config else core.CONFIG_FILE
    try:
        cfg = dict(_load_json(config_path))
    except FileNotFoundError:
        cfg = {}
    except Exception as e:
        print(f"[FAIL] конфиг не читается ({config_path}): {e}")
        return EXIT_VALIDATION

    errors, warns = [], []
    cfg_in, cfg_out, cfg_chat = _apply_overrides(core, cfg, args, errors, warns)
    ff = None
    try:
        ff = core.find_ffmpeg()
    except Exception:
        pass

    _validate(core, cfg, cfg_in, cfg_out, cfg_chat, ff, errors, warns)

    plan = _plan_dict(core, cfg, cfg_in, cfg_out, cfg_chat, ff)
    plan["config"] = config_path

    if errors:
        if args.json:
            _dump_json({"ok": False, "command": "montage", "stage": "validation",
                        "errors": errors, "warnings": warns, "plan": plan})
        else:
            print("Проверка не прошла:")
            for e in errors:
                print(f"  [FAIL] {e}")
            for w in warns:
                print(f"  [WARN] {w}")
        return EXIT_VALIDATION

    if args.dry_run:
        if args.json:
            _dump_json({"ok": True, "command": "montage", "dry_run": True,
                        "plan": plan, "warnings": warns})
        else:
            _print_plan(plan, warns)
            print("\nЭто пробный прогон (--dry-run): ничего не запущено.")
        return EXIT_OK

    result = _run_montage(core, cfg, plan, config_path)
    result["warnings"] = warns + result.get("warnings", [])
    if args.json:
        _dump_json(result)
    return EXIT_OK if result["ok"] else EXIT_RUNTIME


def _run_montage(core, cfg, plan, config_path):
    """Поднимает GUI-приложение в скрытом окне и гоняет его монтаж без кликов."""
    import tkinter as tk

    # конфиг с наложенными аргументами подсовываем как временный studio_config.json,
    # чтобы load_settings() применил его теми же путями, что и в GUI.
    # Папку держим рядом с логами: системный TEMP может быть недоступен на запись.
    run_dir = os.path.join(core.LOG_DIR, f"job_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}")
    os.makedirs(run_dir, exist_ok=True)
    merged = os.path.join(run_dir, "studio_config.json")
    with open(merged, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    original_config = core.CONFIG_FILE
    core.CONFIG_FILE = merged
    if hasattr(core, "_studio_cfg"):
        core._studio_cfg.CONFIG_FILE = merged

    # никаких диалогов: пайплайн любит звать messagebox из фонового потока
    orig_msgboxes = {name: getattr(core.messagebox, name) for name in ("showinfo", "showwarning", "showerror")}
    for name in orig_msgboxes:
        setattr(core.messagebox, name, lambda *a, **k: None)

    root = tk.Tk()
    root.withdraw()
    # без mainloop tkinter.after() из фоновых потоков падает — глушим его,
    # вывод и так идёт в stdout и в файл лога
    root.after = lambda *a, **k: None
    started = time.time()
    state = {"errors": [], "warns": [], "log": None}
    fh = None
    app = None

    try:
        app = core.UnifiedDotaStudioApp(root)

        # свой лог: пишем в тот же файл, что открыло приложение, плюс печатаем в stdout
        state["log"] = app.log_path or os.path.join(core.LOG_DIR, "cli.log")
        try:
            if getattr(app, "_log_fh", None) is not None:
                app._log_fh.close()
        except Exception:
            pass
        app._log_fh = None
        fh = open(state["log"], "a", encoding="utf-8", buffering=1)

        def _log(message):
            line = f"[{time.strftime('%H:%M:%S')}] {message}"
            # в stderr: stdout остаётся чистым для --json
            print(line, file=sys.stderr, flush=True)
            try:
                fh.write(line + "\n")
                fh.flush()
            except Exception:
                pass
            if "ОШИБКА" in str(message):
                state["errors"].append(str(message))
            if "0 сцен" in str(message):
                state["warns"].append("монтаж собрал 0 сцен — проверьте таймкоды карт и детектор убийств")

        app.log = _log
        print(f"Лог: {state['log']}", file=sys.stderr, flush=True)

        swears = str(cfg.get("swears_file", "") or "")
        png = str(cfg.get("overlay_file", "") or "")
        app.run_cutter_pipeline(
            plan["input"], plan["chat"] or "", plan["output"],
            swears if os.path.isfile(swears) else "",
            png if os.path.isfile(png) else "",
        )
    except KeyboardInterrupt:
        raise
    except Exception as e:
        state["errors"].append(f"{type(e).__name__}: {e}")
        print(f"[ОШИБКА] {type(e).__name__}: {e}")
    finally:
        core.CONFIG_FILE = original_config
        if hasattr(core, "_studio_cfg"):
            core._studio_cfg.CONFIG_FILE = original_config
        for name, orig_fn in orig_msgboxes.items():
            setattr(core.messagebox, name, orig_fn)
        if app is not None:
            app._ui_alive = False
        try:
            root.destroy()
        except Exception:
            pass
        shutil.rmtree(run_dir, ignore_errors=True)
        try:
            if fh is not None:
                fh.close()
        except Exception:
            pass

    elapsed = time.time() - started
    out = plan["output"]
    out_ok = os.path.isfile(out) and os.path.getsize(out) > 10000
    ok = out_ok and not state["errors"]
    error = None
    if not ok:
        if state["errors"]:
            error = state["errors"][-1]
        elif not os.path.isfile(out):
            error = f"файл не создан: {out}"
        else:
            error = f"файл слишком мал ({os.path.getsize(out)} байт): {out}"

    return {
        "ok": ok,
        "command": "montage",
        "output": out,
        "output_size": os.path.getsize(out) if os.path.isfile(out) else None,
        "elapsed_sec": round(elapsed, 1),
        "log": state["log"],
        "error": error,
        "warnings": state["warns"],
        "plan": plan,
    }


# ------------------------------------------------------------------------ main

def cmd_cache(args):
    _setup_stdout()
    core = _core()
    if args.clear:
        core.clear_transcript_cache()
        if not args.json:
            print("Кэш расшифровок очищен.")
    n_files, n_bytes = core.transcript_cache_stats()
    if args.json:
        _dump_json({"ok": True, "command": "cache", "files": n_files, "bytes": n_bytes,
                    "dir": core.TRANSCRIPT_CACHE_DIR, "cleared": bool(args.clear)})
    else:
        print(f"Кэш расшифровок: {n_files} файлов, {n_bytes / 1024 / 1024:.1f} МБ")
        print(f"Папка: {core.TRANSCRIPT_CACHE_DIR}")
        if not n_files:
            print("Пусто. Заполнится, когда впервые сгенерируете описание или включите умный добор.")
    return EXIT_OK


def build_parser():
    parser = argparse.ArgumentParser(
        prog="vod_cutter_cli.py",
        description="Dota 2 Studio без GUI: проверка окружения и монтаж матча/серии.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Примеры:\n"
            "  python vod_cutter_cli.py doctor\n"
            "  python vod_cutter_cli.py doctor --json --check-api\n"
            "  python vod_cutter_cli.py montage --input in.mp4 --output out.mp4 --minutes 48 --dry-run\n"
            "  python vod_cutter_cli.py montage --input in.mp4 --output out.mp4 --map 00:03:47-01:24:33\n"
            "  python vod_cutter_cli.py cache --clear\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="проверить окружение (ffmpeg, QSV, whisper, диск, ключ)")
    d.add_argument("--config", help="путь к studio_config.json")
    d.add_argument("--json", action="store_true", help="вывод в JSON")
    d.add_argument("--quick", action="store_true", help="без реального теста QSV и импорта whisper")
    d.add_argument("--check-api", action="store_true", help="проверить ключ DeepSeek запросом к API")
    d.set_defaults(func=cmd_doctor)

    c = sub.add_parser("cache", help="кэш расшифровок: статистика и очистка")
    c.add_argument("--clear", action="store_true", help="удалить все сохранённые расшифровки")
    c.add_argument("--json", action="store_true", help="вывод в JSON")
    c.set_defaults(func=cmd_cache)

    m = sub.add_parser("montage", help="монтаж матча/серии без GUI")
    m.add_argument("--input", "-i", help="исходный VOD")
    m.add_argument("--chat-video", help="видео чата (опционально), пустая строка — отключить")
    m.add_argument("--output", "-o", help="куда сохранить ролик")
    m.add_argument("--minutes", type=int, help=f"хронометраж в минутах ({MIN_MINUTES}–{MAX_MINUTES})")
    m.add_argument("--series", choices=["single", "series"], help="режим: одна карта или серия")
    m.add_argument("--map", action="append", metavar="START-END",
                   help="диапазон карты, можно несколько раз (00:03:47-01:24:33)")
    m.add_argument("--start", help="начало для режима single")
    m.add_argument("--end", help="конец для режима single")
    m.add_argument("--censor", action=argparse.BooleanOptionalAction, default=None,
                   help="цензура матов после монтажа")
    m.add_argument("--smart-fill", action=argparse.BooleanOptionalAction, default=None,
                   help="умный добор моментов через DeepSeek")
    m.add_argument("--kills", action=argparse.BooleanOptionalAction, default=None,
                   help="сохранять все убийства")
    m.add_argument("--teaser", action=argparse.BooleanOptionalAction, default=None, help="тизер в начале")
    m.add_argument("--intro", action=argparse.BooleanOptionalAction, default=None, help="драфт/пики")
    m.add_argument("--outro", action=argparse.BooleanOptionalAction, default=None, help="падение трона")
    m.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=None, help="плавные склейки")
    m.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=None,
                   help="закрывать баннер картинкой")
    m.add_argument("--overlay-file", help="PNG для оверлея")
    m.add_argument("--draft", metavar="MIN,MIN,...", help="длительность драфта по картам: 9,9,9,1.5,1.5")
    m.add_argument("--ad-file", help="рекламный ролик для вставки во время монтажа")
    m.add_argument("--ad-at", metavar="MM:SS[,MM:SS]", help="когда вставлять рекламу (один или несколько через запятую)")
    m.add_argument("--custom-intro", action=argparse.BooleanOptionalAction, default=None,
                   help="вставлять своё видео-интро после хука")
    m.add_argument("--custom-intro-file", help="видеофайл своего интро")
    m.add_argument("--audio-delay", help="сдвиг звука в мс")
    m.add_argument("--config", help="путь к studio_config.json (профиль настроек)")
    m.add_argument("--dry-run", action="store_true", help="только проверить и показать план")
    m.add_argument("--json", action="store_true", help="вывод в JSON")
    m.set_defaults(func=cmd_montage)

    return parser


def main(argv=None):
    _setup_stdout()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nПрервано пользователем.")
        return EXIT_INTERRUPTED
    except Exception as e:
        print(f"[FAIL] {type(e).__name__}: {e}")
        return EXIT_RUNTIME


if __name__ == "__main__":
    sys.exit(main())
