"""Рендер прозрачного чата Twitch из JSON (TwitchDownloader) с эмоутами Twitch / 7TV / BTTV / FFZ."""
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from studio import config as _cfg
from studio.config import (
    EMOTE_CACHE_DIR,
    PIL_AVAILABLE,
    _prune_dir,
)
if PIL_AVAILABLE:
    from PIL import Image, ImageDraw, ImageFont
from studio.ffmpeg_ops import (
    CancelledError,
    _ACTIVE_PROCS,
    _ACTIVE_PROCS_LOCK,
    _SUBPROC_FLAGS,
    check_cancelled,
    ffmpeg_reason,
    is_cancelled,
)

_TWITCH_NICK_PALETTE = [
    (255, 85, 85), (80, 200, 120), (100, 160, 255), (255, 165, 60),
    (210, 120, 255), (0, 215, 205), (255, 110, 199), (255, 215, 70),
    (130, 230, 90), (140, 180, 255), (255, 130, 95), (90, 225, 255),
]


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

