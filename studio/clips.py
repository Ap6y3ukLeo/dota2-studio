"""Скачивание клипов Twitch (yt-dlp), карточки Apple Liquid Glass, boxblur и сборка сборника."""
import os
import re
import shutil
import subprocess
import sys
import time
import numpy as np

from studio import config as _cfg
from studio.config import (
    CV2_AVAILABLE,
    PIL_AVAILABLE,
    find_system_font,
    format_time_hms,
)
if PIL_AVAILABLE:
    from PIL import Image, ImageDraw
if CV2_AVAILABLE:
    import cv2
from studio.ffmpeg_ops import (
    CancelledError,
    _ACTIVE_PROCS,
    _ACTIVE_PROCS_LOCK,
    _SUBPROC_FLAGS,
    _ff_path,
    _run_tracked,
    _write_concat_list,
    check_cancelled,
    ffmpeg_run,
    is_cancelled,
    probe_media,
    video_enc_args,
)
from studio.detectors import (
    detect_banner_box,
    remove_fake_checkerboard_transparency,
)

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

    tmp_dir = os.path.join(_cfg.TEMP_DIR, "clips_norm")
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

