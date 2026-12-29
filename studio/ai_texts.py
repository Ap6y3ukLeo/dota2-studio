"""DeepSeek API: умный добор моментов, отбор Shorts, описания, посты ТГ, опросы, промпты и отчёты таймкодов."""
import json
import os
import re
import urllib.error
import urllib.request

from studio.config import (
    format_time_hms,
    parse_time_str,
)
from studio.speech import (
    transcribe_range,
    transcribe_segments,
)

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

