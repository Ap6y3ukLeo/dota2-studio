"""Движок распознавания речи TinyASR (dkaraush/tinyasr, Telegram) через Wasmtime JIT.

Запускает официальный скомпилированный WebAssembly-модуль `tinyasr-relaxed.wasm`
с квантованной INT4-моделью `en-ru-uk.tzf` (~35 МБ) и `silero_vad.onnx` напрямую на CPU
(с Relaxed SIMD -> AVX2/FMA) и кэшированием скомпилированного `.cwasm`.
"""
import ctypes
import gzip
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

import numpy as np

from . import config as _cfg
from .ffmpeg_ops import CancelledError, check_cancelled

TINYASR_DIR = os.path.join(_cfg.ROOT_DIR, "cache", "tinyasr")

# Официальные артефакты репозитория dkaraush/tinyasr (и зеркало HuggingFace)
_ASSETS = {
    "tinyasr-relaxed.wasm": [
        "https://raw.githubusercontent.com/dkaraush/tinyasr/main/web/tinyasr-relaxed.wasm",
    ],
    "en-ru-uk.tzf": [
        "https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/en-ru-uk.tzf.gz",
        "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz",
    ],
    "silero_vad.onnx": [
        "https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/silero_vad.onnx.gz",
        "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz",
    ],
}

# Термины Dota 2 для встроенного context biasing TinyASR
DOTA2_CONTEXT_WORDS = (
    "Dota 2, Дота, Дахак, Рошан, аегис, БКБ, байбек, хайграунд, мид, керри, саппорт, "
    "оффлейн, хард, варды, смок, ганк, пуш, сплитпуш, трон, бараки, рампага, ультракилл, "
    "триплкилл, аганим, шард, даггер, блинк, форсстафф, глиммер, хекс, рефрешер, торментор, "
    "терзатель, руны, лайн, крипы, фарм, тимфайт, драфт, бан, пик"
)


def _import_wasmtime():
    """Импортирует wasmtime; если запущено вне .venv — пробует подключить .venv/Lib/site-packages."""
    try:
        import wasmtime
        return wasmtime
    except ImportError:
        venv_sp = os.path.join(_cfg.ROOT_DIR, ".venv", "Lib", "site-packages")
        if os.path.isdir(venv_sp) and venv_sp not in sys.path:
            sys.path.append(venv_sp)
            try:
                import wasmtime
                return wasmtime
            except ImportError:
                pass
    return None


def tinyasr_runtime_available() -> bool:
    """True, если рантайм wasmtime доступен для запуска TinyASR."""
    return _import_wasmtime() is not None


def tinyasr_assets_ready() -> bool:
    """True, если все 3 файла (wasm, en-ru-uk.tzf, silero_vad.onnx) уже скачаны локально."""
    return all(
        os.path.exists(os.path.join(TINYASR_DIR, name))
        and os.path.getsize(os.path.join(TINYASR_DIR, name)) > 10_000
        for name in _ASSETS
    )


def ensure_tinyasr_assets(log: Optional[Callable[[str], None]] = None) -> dict[str, str]:
    """Скачивает (если ещё нет) официальные файлы TinyASR в cache/tinyasr/."""
    os.makedirs(TINYASR_DIR, exist_ok=True)
    paths: dict[str, str] = {}
    for filename, urls in _ASSETS.items():
        dst = os.path.join(TINYASR_DIR, filename)
        paths[filename] = dst
        if os.path.exists(dst) and os.path.getsize(dst) > 10_000:
            continue

        last_err = None
        for url in urls:
            try:
                if log:
                    log(f"[TINYASR] Скачиваю {filename}...")
                req = urllib.request.Request(url, headers={"User-Agent": "Dota2Studio/1.0"})
                tmp_dl = dst + ".dl.tmp"
                with urllib.request.urlopen(req, timeout=120) as resp:
                    raw = resp.read()
                if url.endswith(".gz"):
                    raw = gzip.decompress(raw)
                with open(tmp_dl, "wb") as f:
                    f.write(raw)
                os.replace(tmp_dl, dst)
                if log:
                    log(f"[TINYASR] Готово: {filename} ({len(raw) / (1024 * 1024):.1f} МБ)")
                last_err = None
                break
            except Exception as e:
                last_err = e
                if log:
                    log(f"[TINYASR] Не удалось скачать с {url}: {e}")
        if last_err is not None:
            raise RuntimeError(f"Не удалось скачать {filename} для TinyASR: {last_err}")
    return paths


def _read_c_string(mem, store, ptr: int) -> str:
    """Читает NUL-terminated UTF-8 строку из линейной памяти WASM."""
    if not ptr:
        return ""
    data_len = mem.data_len(store)
    if ptr >= data_len:
        return ""
    base = ctypes.addressof(mem.data_ptr(store).contents)
    # Читаем блоками по 4 КБ до нулевого байта
    chunks = []
    pos = ptr
    while pos < data_len:
        n = min(4096, data_len - pos)
        buf = ctypes.string_at(base + pos, n)
        z = buf.find(b"\x00")
        if z != -1:
            chunks.append(buf[:z])
            break
        chunks.append(buf)
        pos += n
    return b"".join(chunks).decode("utf-8", errors="replace")


def _write_bytes(mem, store, ptr: int, data: bytes) -> None:
    if not data:
        return
    base = ctypes.addressof(mem.data_ptr(store).contents)
    ctypes.memmove(base + ptr, data, len(data))


class _TinyAsrWorkerInstance:
    """Один потоко-локальный экземпляр WASM-модуля + загруженной модели TinyASR."""

    def __init__(self, engine, module, asr_bytes: bytes, vad_bytes: bytes):
        wt = _import_wasmtime()
        self.store = wt.Store(engine)
        now_ty = wt.FuncType([], [wt.ValType.f64()])
        now_fn = wt.Func(self.store, now_ty, lambda: time.perf_counter())
        linker = wt.Linker(engine)
        linker.define(self.store, "env", "now", now_fn)
        self.inst = linker.instantiate(self.store, module)
        ex = self.inst.exports(self.store)

        self.mem = ex["memory"]
        self._alloc = ex["tinyasr_alloc"]
        self._dealloc = ex["tinyasr_dealloc"]
        self._load = ex["tinyasr_load"]
        self._free = ex["tinyasr_free"]
        self._file_new = ex["tinyasr_file_new"]
        self._file_set_context = ex.get("tinyasr_file_set_context")
        self._file_push = ex["tinyasr_file_push"]
        self._file_finish = ex["tinyasr_file_finish"]
        self._file_next = ex["tinyasr_file_next"]
        self._file_free = ex["tinyasr_file_free"]

        # Загружаем модель + VAD в память WASM
        p_asr = self._alloc(self.store, len(asr_bytes))
        p_vad = self._alloc(self.store, len(vad_bytes))
        p_err = self._alloc(self.store, 512)
        try:
            _write_bytes(self.mem, self.store, p_asr, asr_bytes)
            _write_bytes(self.mem, self.store, p_vad, vad_bytes)
            self.model_ptr = self._load(self.store, p_asr, len(asr_bytes), p_vad, len(vad_bytes), p_err, 512)
            if not self.model_ptr:
                reason = _read_c_string(self.mem, self.store, p_err) or "unknown error"
                raise RuntimeError(f"tinyasr_load failed: {reason}")
        finally:
            self._dealloc(self.store, p_asr, len(asr_bytes))
            self._dealloc(self.store, p_vad, len(vad_bytes))
            self._dealloc(self.store, p_err, 512)

    def _alloc_cstr(self, s: str) -> tuple[int, int]:
        raw = (s or "").encode("utf-8") + b"\x00"
        ptr = self._alloc(self.store, len(raw))
        _write_bytes(self.mem, self.store, ptr, raw)
        return ptr, len(raw)

    def transcribe_chunk(
        self,
        pcm_f32: np.ndarray,
        time_offset: float = 0.0,
        lang: str = "ru",
        beam: int = 4,
        context_words: str = DOTA2_CONTEXT_WORDS,
        check_cancel_cb: Optional[Callable[[], None]] = None,
    ) -> list[dict]:
        """Распознаёт массив float32 16 кГц моно -> список {'text', 'start', 'end'}."""
        pcm = np.ascontiguousarray(pcm_f32, dtype=np.float32)
        n_total = len(pcm)
        if n_total == 0:
            return []

        p_lang, n_lang = self._alloc_cstr(lang)
        p_err = self._alloc(self.store, 512)
        f_ptr = 0
        try:
            f_ptr = self._file_new(self.store, self.model_ptr, p_lang, int(beam), p_err, 512)
            if not f_ptr:
                reason = _read_c_string(self.mem, self.store, p_err) or "unknown error"
                raise RuntimeError(f"tinyasr_file_new failed: {reason}")
        finally:
            self._dealloc(self.store, p_lang, n_lang)
            self._dealloc(self.store, p_err, 512)

        words: list[dict] = []
        # Подаём порциями по 5 секунд (80 000 сэмплов = 320 КБ) — легко прерывается отменой
        step = 16000 * 5
        p_buf = self._alloc(self.store, step * 4)
        try:
            if context_words and self._file_set_context is not None:
                p_ctx, n_ctx = self._alloc_cstr(context_words)
                try:
                    self._file_set_context(self.store, f_ptr, 0, p_ctx, 0, 1.2)
                finally:
                    self._dealloc(self.store, p_ctx, n_ctx)

            def _drain():
                while True:
                    if check_cancel_cb:
                        check_cancel_cb()
                    res_ptr = self._file_next(self.store, f_ptr)
                    if not res_ptr:
                        break
                    js = _read_c_string(self.mem, self.store, res_ptr)
                    if not js:
                        continue
                    try:
                        arr = json.loads(js)
                    except Exception:
                        continue
                    for item in arr:
                        txt = str(item.get("text", "")).strip()
                        if not txt:
                            continue
                        st = float(item.get("start", 0.0)) + time_offset
                        en = float(item.get("end", st)) + time_offset
                        words.append({"text": txt, "start": st, "end": max(st, en)})

            pos = 0
            while pos < n_total:
                if check_cancel_cb:
                    check_cancel_cb()
                end = min(n_total, pos + step)
                sub = pcm[pos:end]
                raw = sub.tobytes()
                _write_bytes(self.mem, self.store, p_buf, raw)
                self._file_push(self.store, f_ptr, p_buf, end - pos)
                _drain()
                pos = end

            self._file_finish(self.store, f_ptr)
            _drain()
            return words
        finally:
            self._dealloc(self.store, p_buf, step * 4)
            if f_ptr:
                self._file_free(self.store, f_ptr)


class TinyAsrEngine:
    """Потокобезопасный менеджер TinyASR с кэшем скомпилированного `.cwasm` и параллельным пулом."""

    def __init__(self, log: Optional[Callable[[str], None]] = None):
        wt = _import_wasmtime()
        if wt is None:
            raise RuntimeError("Пакет wasmtime не установлен (нужен для запуска TinyASR).")

        paths = ensure_tinyasr_assets(log=log)
        cfg = wt.Config()
        try:
            cfg.wasm_simd = True
            cfg.wasm_relaxed_simd = True
        except Exception:
            pass
        self._engine = wt.Engine(cfg)

        wasm_path = paths["tinyasr-relaxed.wasm"]
        cwasm_path = os.path.join(TINYASR_DIR, f"tinyasr-relaxed_{os.path.getsize(wasm_path)}.cwasm")
        self._module = None
        if os.path.exists(cwasm_path):
            try:
                self._module = wt.Module.deserialize_file(self._engine, cwasm_path)
            except Exception:
                self._module = None
        if self._module is None:
            if log:
                log("[TINYASR] Первичная JIT-компиляция WASM (кэшируется на диск)...")
            self._module = wt.Module.from_file(self._engine, wasm_path)
            try:
                tmp_c = cwasm_path + ".tmp"
                with open(tmp_c, "wb") as f:
                    f.write(self._module.serialize())
                os.replace(tmp_c, cwasm_path)
            except Exception:
                pass

        with open(paths["en-ru-uk.tzf"], "rb") as f:
            self._asr_bytes = f.read()
        with open(paths["silero_vad.onnx"], "rb") as f:
            self._vad_bytes = f.read()

        self._pool_lock = threading.Lock()
        self._pool: list[_TinyAsrWorkerInstance] = []

    def _acquire_worker(self) -> _TinyAsrWorkerInstance:
        with self._pool_lock:
            if self._pool:
                return self._pool.pop()
        return _TinyAsrWorkerInstance(self._engine, self._module, self._asr_bytes, self._vad_bytes)

    def _release_worker(self, w: _TinyAsrWorkerInstance) -> None:
        with self._pool_lock:
            if len(self._pool) < 4:
                self._pool.append(w)

    @staticmethod
    def _split_chunks_on_silence(pcm: np.ndarray, sr: int, n_chunks: int) -> list[tuple[int, int]]:
        """Режет длинный сигнал на n_chunks по самому тихому участку около точки деления (±10 с)."""
        total = len(pcm)
        if n_chunks <= 1 or total < sr * 120:
            return [(0, total)]
        cuts = [0]
        win = sr // 2  # 0.5 с окно RMS
        for k in range(1, n_chunks):
            ideal = int(total * k / n_chunks)
            lo = max(cuts[-1] + sr * 30, ideal - sr * 10)
            hi = min(total - sr * 30, ideal + sr * 10)
            if hi <= lo + win:
                cuts.append(ideal)
                continue
            seg = pcm[lo:hi]
            n_w = len(seg) // win
            if n_w <= 0:
                cuts.append(ideal)
                continue
            rms = np.mean(seg[: n_w * win].reshape(n_w, win) ** 2, axis=1)
            best_i = int(np.argmin(rms))
            cuts.append(lo + best_i * win + win // 2)
        cuts.append(total)
        return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]

    def transcribe_pcm(
        self,
        pcm_f32: np.ndarray,
        lang: str = "ru",
        beam: int = 4,
        context_words: str = DOTA2_CONTEXT_WORDS,
        max_workers: Optional[int] = None,
        log: Optional[Callable[[str], None]] = None,
    ) -> list[dict]:
        """Распознаёт float32 16 кГц моно (автоматически распараллеливает длинные аудио по ядрам CPU)."""
        pcm = np.ascontiguousarray(pcm_f32, dtype=np.float32)
        dur_s = len(pcm) / 16000.0
        if dur_s <= 0.05:
            return []

        if max_workers is None:
            cpus = os.cpu_count() or 2
            max_workers = min(4, max(1, cpus // 2))
        n_chunks = max_workers if dur_s >= 120.0 else 1
        ranges = self._split_chunks_on_silence(pcm, 16000, n_chunks)

        def _run_one(s_idx: int, e_idx: int) -> list[dict]:
            w = self._acquire_worker()
            try:
                return w.transcribe_chunk(
                    pcm[s_idx:e_idx],
                    time_offset=s_idx / 16000.0,
                    lang=lang,
                    beam=beam,
                    context_words=context_words,
                    check_cancel_cb=check_cancelled,
                )
            finally:
                self._release_worker(w)

        if len(ranges) == 1:
            return _run_one(ranges[0][0], ranges[0][1])

        if log:
            log(f"[TINYASR] Параллельная расшифровка в {len(ranges)} потоках ({dur_s / 60.0:.1f} мин)...")
        all_words: list[dict] = []
        with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            futs = [pool.submit(_run_one, s, e) for s, e in ranges]
            for fut in as_completed(futs):
                check_cancelled()
                all_words.extend(fut.result())
        all_words.sort(key=lambda x: (x["start"], x["end"]))
        return all_words


_TINYASR_ENGINE: Optional[TinyAsrEngine] = None
_TINYASR_LOCK = threading.Lock()


def get_tinyasr_engine(log: Optional[Callable[[str], None]] = None) -> TinyAsrEngine:
    global _TINYASR_ENGINE
    if _TINYASR_ENGINE is None:
        with _TINYASR_LOCK:
            if _TINYASR_ENGINE is None:
                _TINYASR_ENGINE = TinyAsrEngine(log=log)
    return _TINYASR_ENGINE


def words_to_segments(words: list[dict], max_gap: float = 1.6, max_dur: float = 12.0) -> list[tuple[float, str]]:
    """Группирует слова TinyASR в фразы (start_sec, text) — совместимо с форматом transcribe_segments."""
    if not words:
        return []
    rows: list[tuple[float, str]] = []
    cur_start = words[0]["start"]
    cur_end = words[0]["end"]
    buf: list[str] = []

    def _flush():
        nonlocal buf
        txt = " ".join(buf).strip()
        if txt:
            rows.append((cur_start, txt))
        buf = []

    for w in words:
        t = w["text"].strip()
        if not t:
            continue
        if buf and (w["start"] - cur_end > max_gap or (w["end"] - cur_start) > max_dur):
            _flush()
            cur_start = w["start"]
        if not buf:
            cur_start = w["start"]
        buf.append(t)
        cur_end = max(cur_end, w["end"])
        if t.endswith((".", "!", "?")):
            _flush()
    _flush()
    return rows
