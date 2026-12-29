"""Главное окно Dota 2 Studio на PySide6 (Qt 6)."""
import json
import os
import sys
import tempfile
import threading
import time
from typing import Callable, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from studio import config as _studio_cfg
from studio.clips import CLIP_TITLE_ANIMS
from studio.config import (
    CONFIG_FILE,
    ROOT_DIR,
    _config_value,
    _protect_secret,
    _unprotect_secret,
    find_default_overlay_image,
    find_default_swears_file,
    format_time_hms,
    open_run_log,
    prune_run_logs,
)
from studio.ffmpeg_ops import find_ffmpeg, qsv_available, request_cancel, reset_cancel, use_qsv
from studio.pipelines import PipelineContext
from .roi_dialog import RoiSelectorDialog
from .tab_montage import MontageTab
from .tabs_extra import (
    AdTab,
    CensorTab,
    ChatJsonTab,
    ClipsTab,
    DescTab,
    OverlayTab,
    ReactTab,
    ShortsTab,
)
from .theme import apply_app_theme, enable_windows_dark_titlebar
from .widgets import LogConsole, ToggleSwitch


class _UiBridge(QtCore.QObject):
    """Потокобезопасный мост сигналов из воркеров в главный поток Qt."""
    logSig = QtCore.Signal(str)
    progressSig = QtCore.Signal(float, str, object)
    infoSig = QtCore.Signal(str, str)
    errorSig = QtCore.Signal(str, str)
    doneSig = QtCore.Signal()
    callSig = QtCore.Signal(object)


class DotaStudioWindow(QtWidgets.QMainWindow):
    """Главное окно Dota 2 Studio (Qt 6)."""

    def __init__(self):
        super().__init__()
        self.root_dir = ROOT_DIR
        self.setWindowTitle("Dota 2 Studio")
        self.resize(1340, 860)
        self.setMinimumSize(1020, 680)

        prune_run_logs()
        self.log_path, self._log_fh = open_run_log("studio_qt")
        self._busy = False
        self._vod_audio_cache: dict = {}
        self.ffmpeg_bin = find_ffmpeg()

        self._bridge = _UiBridge(self)
        self._bridge.logSig.connect(self._append_log)
        self._bridge.progressSig.connect(self._apply_progress)
        self._bridge.infoSig.connect(lambda t, m: QtWidgets.QMessageBox.information(self, t, m))
        self._bridge.errorSig.connect(lambda t, m: QtWidgets.QMessageBox.critical(self, t, m))
        self._bridge.doneSig.connect(lambda: self.set_busy(False))
        self._bridge.callSig.connect(lambda fn: fn())

        self._build_ui()
        self.load_settings()

        if self.log_path:
            self.log(f"[СИСТЕМА] Лог сессии: {self.log_path}")
        if not self.ffmpeg_bin:
            self.log("[ВНИМАНИЕ] ffmpeg.exe не найден рядом со скриптом и в PATH.")
        else:
            threading.Thread(target=self._probe_gpu_async, daemon=True).start()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        enable_windows_dark_titlebar(self)

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root_lay = QtWidgets.QHBoxLayout(central)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        # ---- ЛЕВЫЙ САЙДБАР ----
        sidebar = QtWidgets.QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(226)
        sb_lay = QtWidgets.QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(12, 16, 12, 14)
        sb_lay.setSpacing(4)

        brand_title = QtWidgets.QLabel("Dota 2 Studio")
        brand_title.setObjectName("BrandTitle")
        brand_sub = QtWidgets.QLabel("Qt6 · Локальный видеомонтаж")
        brand_sub.setObjectName("BrandSub")
        sb_lay.addWidget(brand_title)
        sb_lay.addWidget(brand_sub)
        sb_lay.addSpacing(12)

        # Создаём вкладки
        self.tab_montage = MontageTab(self)
        self.tab_react = ReactTab(self)
        self.tab_clips = ClipsTab(self)
        self.tab_shorts = ShortsTab(self)
        self.tab_censor = CensorTab(self)
        self.tab_overlay = OverlayTab(self)
        self.tab_ad = AdTab(self)
        self.tab_desc = DescTab(self)
        self.tab_chat_json = ChatJsonTab(self)

        self._pages = [
            ("Монтаж VOD", self.tab_montage, "ОСНОВНОЕ"),
            ("Реакции и кейсы", self.tab_react, None),
            ("Топ клипы Twitch", self.tab_clips, None),
            ("Shorts / TikTok 9:16", self.tab_shorts, None),
            ("Цензура матов", self.tab_censor, "ИНСТРУМЕНТЫ"),
            ("Закрыть баннер", self.tab_overlay, None),
            ("Вставка рекламы", self.tab_ad, None),
            ("Описание (DeepSeek)", self.tab_desc, None),
            ("Чат (JSON → альфа)", self.tab_chat_json, None),
        ]

        self.stack = QtWidgets.QStackedWidget()
        self._nav_buttons: list[QtWidgets.QPushButton] = []

        for idx, (label, widget, section_hdr) in enumerate(self._pages):
            if section_hdr:
                if idx > 0:
                    sb_lay.addSpacing(8)
                sec = QtWidgets.QLabel(section_hdr)
                sec.setObjectName("NavSection")
                sb_lay.addWidget(sec)

            btn = QtWidgets.QPushButton(f"{idx + 1}   {label}")
            btn.setProperty("navItem", True)
            btn.setProperty("active", idx == 0)
            btn.setCursor(QtCore.Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self.switch_tab(i))
            sb_lay.addWidget(btn)
            self._nav_buttons.append(btn)
            self.stack.addWidget(widget)

            sc = QtGui.QShortcut(QtGui.QKeySequence(f"Ctrl+{idx + 1}"), self)
            sc.activated.connect(lambda i=idx: self.switch_tab(i))

        sb_lay.addStretch(1)

        # Нижний системный блок в сайдбаре: GPU статус, TEMP, Keep-Awake
        div = QtWidgets.QFrame()
        div.setFixedHeight(1)
        div.setStyleSheet("background:#222736; border:none;")
        sb_lay.addWidget(div)
        sb_lay.addSpacing(8)

        gpu_row = QtWidgets.QHBoxLayout()
        gpu_lbl = QtWidgets.QLabel("Кодер:")
        gpu_lbl.setObjectName("HintLabel")
        gpu_row.addWidget(gpu_lbl)
        self.gpu_pill = QtWidgets.QLabel("проверка...")
        self.gpu_pill.setObjectName("StatusPill")
        gpu_row.addWidget(self.gpu_pill)
        gpu_row.addStretch(1)
        sb_lay.addLayout(gpu_row)
        sb_lay.addSpacing(6)

        asr_lbl = QtWidgets.QLabel("Распознавание речи (ASR):")
        asr_lbl.setObjectName("HintLabel")
        sb_lay.addWidget(asr_lbl)
        self.asr_combo = QtWidgets.QComboBox()
        self.asr_combo.addItem("TinyASR (быстрый CPU)", "tinyasr")
        self.asr_combo.addItem("Whisper (base)", "whisper")
        self.asr_combo.setToolTip(
            "TinyASR (Telegram): в 2× быстрее на CPU, ~35 МБ, точнее русский и дотерский сленг.\n"
            "Whisper (base): запасной классический движок faster-whisper."
        )
        self.asr_combo.currentIndexChanged.connect(self._on_asr_changed)
        sb_lay.addWidget(self.asr_combo)
        sb_lay.addSpacing(4)

        self.sw_seamless_censor = ToggleSwitch("Бесшовный mute", True)
        self.sw_seamless_censor.setToolTip(
            "GTCRN вырезает только голос на мате — звуки игры и музыка не пропадают в тишину."
        )
        self.sw_seamless_censor.toggled.connect(self._on_seamless_changed)
        sb_lay.addWidget(self.sw_seamless_censor)
        sb_lay.addSpacing(4)

        self.sw_keep_awake = ToggleSwitch("Не давать ПК уснуть", True)
        self.sw_keep_awake.toggled.connect(lambda _: self.save_settings())
        sb_lay.addWidget(self.sw_keep_awake)
        sb_lay.addSpacing(6)

        temp_row = QtWidgets.QHBoxLayout()
        temp_row.setSpacing(6)
        self.btn_temp = QtWidgets.QPushButton("Папка TEMP...")
        self.btn_temp.setToolTip(_studio_cfg.TEMP_DIR)
        self.btn_temp.clicked.connect(self.choose_temp_dir)
        temp_row.addWidget(self.btn_temp, 1)

        btn_open_tmp = QtWidgets.QPushButton("Открыть")
        btn_open_tmp.setProperty("variant", "ghost")
        btn_open_tmp.clicked.connect(self.open_temp_dir)
        temp_row.addWidget(btn_open_tmp)
        sb_lay.addLayout(temp_row)

        self.temp_lbl = QtWidgets.QLabel(self._short_path(_studio_cfg.TEMP_DIR))
        self.temp_lbl.setObjectName("HintLabel")
        self.temp_lbl.setToolTip(_studio_cfg.TEMP_DIR)
        sb_lay.addWidget(self.temp_lbl)

        root_lay.addWidget(sidebar)

        # ---- ПРАВАЯ ОБЛАСТЬ: СТЕК ВКЛАДОК + РЕЗИЗАБЛ КОНСОЛЬ ----
        right_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right_splitter.setChildrenCollapsible(False)
        right_splitter.addWidget(self.stack)

        # Нижний док: статус-бар задачи + консоль событий
        dock = QtWidgets.QFrame()
        dock.setObjectName("BottomDock")
        dock_lay = QtWidgets.QVBoxLayout(dock)
        dock_lay.setContentsMargins(16, 10, 16, 12)
        dock_lay.setSpacing(7)

        status_row = QtWidgets.QHBoxLayout()
        status_row.setSpacing(10)
        self.stage_lbl = QtWidgets.QLabel("Готов к работе")
        self.stage_lbl.setStyleSheet("font-weight: 600; font-size: 12.5px;")
        status_row.addWidget(self.stage_lbl, 1)

        self.pct_lbl = QtWidgets.QLabel("")
        self.pct_lbl.setObjectName("HintLabel")
        self.pct_lbl.setProperty("mono", True)
        status_row.addWidget(self.pct_lbl)

        self.btn_stop = QtWidgets.QPushButton("Стоп")
        self.btn_stop.setProperty("variant", "danger")
        self.btn_stop.setFixedWidth(84)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_current_task)
        status_row.addWidget(self.btn_stop)

        btn_copy_log = QtWidgets.QPushButton("Копировать")
        btn_copy_log.setProperty("variant", "ghost")
        btn_copy_log.clicked.connect(self._copy_logs)
        status_row.addWidget(btn_copy_log)

        btn_clr_log = QtWidgets.QPushButton("Очистить")
        btn_clr_log.setProperty("variant", "ghost")
        btn_clr_log.clicked.connect(lambda: self.log_console.clear())
        status_row.addWidget(btn_clr_log)
        dock_lay.addLayout(status_row)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(7)
        self.progress_bar.setTextVisible(False)
        dock_lay.addWidget(self.progress_bar)

        self.log_console = LogConsole()
        self.log_console.setMinimumHeight(90)
        dock_lay.addWidget(self.log_console, 1)

        right_splitter.addWidget(dock)
        right_splitter.setStretchFactor(0, 4)
        right_splitter.setStretchFactor(1, 1)
        right_splitter.setSizes([640, 185])
        root_lay.addWidget(right_splitter, 1)

    @staticmethod
    def _short_path(p: str, limit: int = 28) -> str:
        return p if len(p) <= limit else ("…" + p[-(limit - 1):])

    def switch_tab(self, idx: int) -> None:
        if 0 <= idx < self.stack.count():
            self.stack.setCurrentIndex(idx)
            for i, btn in enumerate(self._nav_buttons):
                btn.setProperty("active", i == idx)
                btn.style().unpolish(btn)
                btn.style().polish(btn)

    def _probe_gpu_async(self) -> None:
        if not self.ffmpeg_bin:
            return
        if not _config_value("use_gpu_qsv", True):
            self.run_on_ui(lambda: self._set_gpu_pill("CPU (в конфиге)", "cpu"))
            self.log("[СИСТЕМА] Кодирование: CPU libx264 (use_gpu_qsv=false).")
            return
        ok = qsv_available(self.ffmpeg_bin)
        if ok:
            self.run_on_ui(lambda: self._set_gpu_pill("Intel QSV (GPU)", "gpu"))
            self.log("[СИСТЕМА] Кодирование: Intel Quick Sync (GPU).")
        else:
            self.run_on_ui(lambda: self._set_gpu_pill("CPU libx264", "cpu"))
            self.log("[СИСТЕМА] Кодирование: CPU libx264 (QSV недоступен).")

    def _set_gpu_pill(self, text: str, mode: str) -> None:
        self.gpu_pill.setText(text)
        self.gpu_pill.setProperty("mode", mode)
        self.gpu_pill.style().unpolish(self.gpu_pill)
        self.gpu_pill.style().polish(self.gpu_pill)

    def _on_asr_changed(self) -> None:
        eng = str(self.asr_combo.currentData() or "tinyasr")
        _studio_cfg.ASR_ENGINE = eng
        if not getattr(self, "_loading_settings", False):
            self.save_settings()
            label = "TinyASR (en-ru-uk, CPU INT4)" if eng == "tinyasr" else "Whisper (base)"
            self.log(f"[СИСТЕМА] Движок распознавания речи (ASR): {label}")

    def _on_seamless_changed(self, checked: bool) -> None:
        _studio_cfg.SEAMLESS_CENSOR = bool(checked)
        if not getattr(self, "_loading_settings", False):
            self.save_settings()
            mode = "бесшовный (GTCRN, только голос)" if checked else "классический (тишина)"
            self.log(f"[СИСТЕМА] Режим цензуры матов: {mode}")

    # ---------------- ПОТОКОБЕЗОПАСНЫЕ КОЛБЭКИ ----------------
    def log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        fh = getattr(self, "_log_fh", None)
        if fh is not None:
            try:
                fh.write(line + "\n")
            except Exception:
                pass
        self._bridge.logSig.emit(line)

    def _append_log(self, line: str) -> None:
        self.log_console.append_line(line)

    def set_progress(self, pct: float, stage: str = "", eta_sec: Optional[float] = None) -> None:
        self._bridge.progressSig.emit(float(pct), str(stage or ""), eta_sec)

    def _apply_progress(self, pct: float, stage: str, eta_sec) -> None:
        clamped = max(0.0, min(100.0, pct))
        self.progress_bar.setValue(int(round(clamped * 10.0)))
        if stage:
            self.stage_lbl.setText(stage)
        eta_txt = f" · осталось ~{format_time_hms(eta_sec)}" if (eta_sec is not None and eta_sec >= 1.0) else ""
        self.pct_lbl.setText(f"{clamped:.0f}%{eta_txt}" if clamped > 0 else "")

    def show_info(self, title: str, msg: str) -> None:
        self._bridge.infoSig.emit(title, msg)

    def show_error(self, title: str, msg: str) -> None:
        self._bridge.errorSig.emit(title, msg)

    def run_on_ui(self, fn: Callable[[], None]) -> None:
        self._bridge.callSig.emit(fn)

    def make_pipeline_ctx(self) -> PipelineContext:
        return PipelineContext(
            ffmpeg_bin=self.ffmpeg_bin,
            log=self.log,
            progress=self.set_progress,
            on_info=self.show_info,
            on_error=self.show_error,
            on_done=lambda: self._bridge.doneSig.emit(),
            deepseek_key=self.get_deepseek_key(),
            vod_audio_cache=self._vod_audio_cache,
        )

    def get_deepseek_key(self) -> str:
        return self.tab_desc.api_key.text().strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip()

    def sync_swears_paths(self, path: str) -> None:
        norm = os.path.normpath(path)
        for picker in (
            self.tab_montage.swears_file,
            self.tab_clips.swears_file,
            self.tab_shorts.swears_file,
            self.tab_censor.swears_file,
        ):
            picker.setText(norm)

    def open_roi_picker(self, video_path: str, title: str, overlays=None, initial_box=None):
        vp = (video_path or "").strip()
        if not vp or not os.path.exists(vp):
            self.show_error("Видео не выбрано", "Сначала выберите исходное видео, чтобы открыть кадр.")
            return None
        dlg = RoiSelectorDialog(self.ffmpeg_bin, vp, title=title, overlays=overlays, initial_box=initial_box, parent=self)
        if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.selected_box:
            return dlg.selected_box, dlg.frame_size
        return None

    def set_busy(self, busy: bool = True) -> None:
        self._busy = busy
        if busy:
            reset_cancel()
            self.progress_bar.setValue(0)
            self.stage_lbl.setText("Выполняется задача...")
            self.pct_lbl.setText("")
            self._set_keep_awake(self.sw_keep_awake.isChecked())
        else:
            self.progress_bar.setValue(0)
            self.stage_lbl.setText("Готов к работе")
            self.pct_lbl.setText("")
            self._set_keep_awake(False)

        self.btn_stop.setEnabled(busy)
        for _lbl, widget, _sec in self._pages:
            if hasattr(widget, "set_busy_controls"):
                widget.set_busy_controls(busy)

    def stop_current_task(self) -> None:
        self.log("[СИСТЕМА] Запрошена остановка текущей задачи...")
        request_cancel()
        self.btn_stop.setEnabled(False)

    def _copy_logs(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self.log_console.toPlainText())
        self.stage_lbl.setText("Лог скопирован в буфер обмена")

    def _set_keep_awake(self, active: bool) -> None:
        if os.name != "nt":
            return
        try:
            import ctypes
            ES_CONTINUOUS = 0x80000000
            ES_SYSTEM_REQUIRED = 0x00000001
            flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if active else ES_CONTINUOUS
            ctypes.windll.kernel32.SetThreadExecutionState(flags)
        except Exception:
            pass

    def choose_temp_dir(self) -> None:
        dn = QtWidgets.QFileDialog.getExistingDirectory(self, "Папка для временных файлов", _studio_cfg.TEMP_DIR)
        if not dn:
            return
        dn = os.path.normpath(dn)
        try:
            os.makedirs(dn, exist_ok=True)
            probe = os.path.join(dn, f".probe_{os.getpid()}")
            with open(probe, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(probe)
        except Exception as e:
            self.show_error("Папка недоступна", f"Нельзя писать в {dn}:\n{e}")
            return
        _studio_cfg.TEMP_DIR = dn
        tempfile.tempdir = dn
        self.temp_lbl.setText(self._short_path(dn))
        self.temp_lbl.setToolTip(dn)
        self.btn_temp.setToolTip(dn)
        self.save_settings()
        self.log(f"[СИСТЕМА] Папка временных файлов: {dn}")

    def open_temp_dir(self) -> None:
        try:
            os.makedirs(_studio_cfg.TEMP_DIR, exist_ok=True)
            os.startfile(_studio_cfg.TEMP_DIR)
        except Exception as e:
            self.log(f"[СИСТЕМА] Не удалось открыть папку TEMP: {e}")

    # ---------------- КОНФИГ (100% СОВМЕСТИМОСТЬ С studio_config.json) ----------------
    def save_settings(self) -> None:
        m = self.tab_montage
        r = self.tab_react
        cl = self.tab_clips
        sh = self.tab_shorts
        ce = self.tab_censor
        ov = self.tab_overlay
        ad = self.tab_ad
        ds = self.tab_desc
        cj = self.tab_chat_json

        cx, cy, cw, ch = m.chat_coords.box()
        bx, by, bw, bh = m.banner_coords.box()
        tx, ty, tw, th = m.teaser_cam_coords.box()
        rcx, rcy, rcw, rch = r.chat_coords.box()
        rbx, rby, rbw, rbh = r.banner_coords.box()
        cb1x, cb1y, cb1w, cb1h = cl.blur1.box()
        cb2x, cb2y, cb2w, cb2h = cl.blur2.box()
        sc1x, sc1y, sc1w, sc1h = sh.cam1.box()
        sc2x, sc2y, sc2w, sc2h = sh.cam2.box()
        sx, sy, sw_, sh_ = ov.coords.box()

        config = {
            "temp_dir": _studio_cfg.TEMP_DIR,
            "keep_awake": bool(self.sw_keep_awake.isChecked()),
            "use_gpu_qsv": bool(_config_value("use_gpu_qsv", True)),
            "asr_engine": str(self.asr_combo.currentData() or "tinyasr"),
            "seamless_censor": bool(self.sw_seamless_censor.isChecked()),
            "cut_input": m.cut_input.text(),
            "cut_chat_vid": m.cut_chat_vid.text(),
            "cut_chat_json": m.cut_chat_json.text(),
            "cut_output": m.cut_output.text(),
            "use_chat": bool(m.sw_use_chat.isChecked()),
            "chat_x": str(cx), "chat_y": str(cy), "chat_w": str(cw), "chat_h": str(ch),
            "use_overlay": bool(m.sw_use_overlay.isChecked()),
            "overlay_file": m.overlay_file.text(),
            "use_blur": bool(m.sw_use_blur.isChecked()),
            "cut_blur_zones": [list(z) for z in m.cut_blur_zones],
            "legacy_cutter_mode": bool(m.sw_legacy.isChecked()),
            "tg_full_maps": bool(m.sw_tg_full.isChecked()),
            "tg_full_limit": m.tg_limit.currentText(),
            "cut_x": str(bx), "cut_y": str(by), "cut_w": str(bw), "cut_h": str(bh),
            "swears_file": m.swears_file.text(),
            "series_mode": "series" if m.rb_series.isChecked() else "single",
            "start_time": m.start_time.text(),
            "end_time": m.end_time.text(),
            "m1_s": m.map_edits[0][0].text(), "m1_e": m.map_edits[0][1].text(),
            "m2_s": m.map_edits[1][0].text(), "m2_e": m.map_edits[1][1].text(),
            "m3_s": m.map_edits[2][0].text(), "m3_e": m.map_edits[2][1].text(),
            "m4_s": m.map_edits[3][0].text(), "m4_e": m.map_edits[3][1].text(),
            "m5_s": m.map_edits[4][0].text(), "m5_e": m.map_edits[4][1].text(),
            "draft_min": [f"{sp.value():.1f}" for sp in m.draft_spins],
            "cut_duration": int(m.cut_slider.value()),
            "keep_teaser": bool(m.sw_teaser.isChecked()),
            "keep_intro": bool(m.sw_intro.isChecked()),
            "keep_outro": bool(m.sw_outro.isChecked()),
            "keep_kills": bool(m.sw_kills.isChecked()),
            "smart_fill": bool(m.sw_smart.isChecked()),
            "teaser_cam": bool(m.sw_teaser_cam.isChecked()),
            "teaser_cam_x": str(tx), "teaser_cam_y": str(ty), "teaser_cam_w": str(tw), "teaser_cam_h": str(th),
            "smooth_cuts": bool(m.sw_smooth.isChecked()),
            "censor_after_cut": bool(m.sw_censor.isChecked()),
            "audio_delay": str(m.audio_delay.value()),
            "custom_intro": bool(m.sw_custom_intro.isChecked()),
            "custom_intro_file": m.custom_intro_file.text(),
            "ad_cut_on": bool(m.sw_ad_cut.isChecked()),
            "ad_cut_file": m.ad_cut_file.text(),
            "ad_cut_time": m.ad_cut_time.text(),
            "ad_src": ad.src_vid.text(),
            "ad_file": ad.ad_vid.text(),
            "ad_out": ad.out_vid.text(),
            "ad_time": ad.ad_time.text(),
            "desc_video": ds.desc_video.text(),
            "desc_out": ds.desc_out.text(),
            "deepseek_key": _protect_secret(ds.api_key.text()),
            "desc_context": ds.context_edit.text(),
            "desc_do_yt": bool(ds.sw_yt.isChecked()),
            "desc_do_tg": bool(ds.sw_tg.isChecked()),
            "desc_do_polls": bool(ds.sw_polls.isChecked()),
            "desc_do_thumb": bool(ds.sw_thumb.isChecked()),
            "thumb_cam_x": str(ds.thumb_cam.box()[0]),
            "thumb_cam_y": str(ds.thumb_cam.box()[1]),
            "thumb_cam_w": str(ds.thumb_cam.box()[2]),
            "thumb_cam_h": str(ds.thumb_cam.box()[3]),
            "thumb_count": str(ds.thumb_count.value()),
            "thumb_cutout": bool(ds.sw_thumb_cutout.isChecked()),
            "chat_json_in": cj.json_in.text(),
            "chat_json_out": cj.vid_out.text(),
            "chat_json_w": str(cj.w_spin.value()),
            "chat_json_h": str(cj.h_spin.value()),
            "chat_json_font": str(cj.font_spin.value()),
            "chat_json_fps": cj.fps_combo.currentText(),
            "chat_json_emotes": bool(cj.sw_emotes.isChecked()),
            "chat_json_anim": bool(cj.sw_anim.isChecked()),
            "chat_json_outline": bool(cj.sw_outline.isChecked()),
            "chat_json_autofill": bool(cj.sw_autofill.isChecked()),
            # Реакции
            "react_input": r.react_input.text(),
            "react_chat_vid": r.react_chat_vid.text(),
            "react_output": r.react_output.text(),
            "react_use_chat": bool(r.sw_chat.isChecked()),
            "react_chat_x": str(rcx), "react_chat_y": str(rcy), "react_chat_w": str(rcw), "react_chat_h": str(rch),
            "react_use_overlay": bool(r.sw_overlay.isChecked()),
            "react_overlay_file": r.overlay_file.text(),
            "react_x": str(rbx), "react_y": str(rby), "react_w": str(rbw), "react_h": str(rbh),
            "react_fragments": [{"start": x["start"].text().strip(), "end": x["end"].text().strip()} for x in r.frag_rows],
            "react_mode": r.mode_combo.currentText(),
            "react_cut_donations": bool(r.sw_donations.isChecked()),
            "react_max_pause": str(r.max_pause.value()),
            # Клипы
            "clips_channel": cl.channel.text().strip(),
            "clips_period": cl.period.currentText(),
            "clips_count": str(cl.count.value()),
            "clips_out": cl.out_file.text(),
            "clips_titles": bool(cl.sw_titles.isChecked()),
            "clips_title_anim": cl.title_anim.currentText(),
            "clips_fade": bool(cl.sw_fade.isChecked()),
            "clips_censor": bool(cl.sw_censor.isChecked()),
            "clips_swears": cl.swears_file.text(),
            "clips_overlay": bool(cl.sw_overlay.isChecked()),
            "clips_blur_manual": bool(cl.sw_manual.isChecked()),
            "clips_blur_x": str(cb1x), "clips_blur_y": str(cb1y), "clips_blur_w": str(cb1w), "clips_blur_h": str(cb1h),
            "clips_blur2_on": bool(cl.sw_blur2.isChecked()),
            "clips_blur2_x": str(cb2x), "clips_blur2_y": str(cb2y), "clips_blur2_w": str(cb2w), "clips_blur2_h": str(cb2h),
            "clips_blur_ref_w": int(cl.blur_ref_w),
            "clips_blur_ref_h": int(cl.blur_ref_h),
            "clips_png": "",
            # Shorts
            "shorts_input": sh.input_vid.text(),
            "shorts_out_dir": sh.out_dir.text(),
            "shorts_cam_x": str(sc1x), "shorts_cam_y": str(sc1y), "shorts_cam_w": str(sc1w), "shorts_cam_h": str(sc1h),
            "shorts_cam2_on": bool(sh.sw_cam2.isChecked()),
            "shorts_cam2_x": str(sc2x), "shorts_cam2_y": str(sc2y), "shorts_cam2_w": str(sc2w), "shorts_cam2_h": str(sc2h),
            "shorts_count": str(sh.count.value()),
            "shorts_duration": int(sh.dur_slider.value()),
            "shorts_censor": bool(sh.sw_censor.isChecked()),
            "shorts_swears": sh.swears_file.text(),
            "shorts_ad": bool(sh.sw_ad.isChecked()),
            "shorts_ad_file": sh.ad_file.text(),
            "shorts_smart": bool(sh.sw_smart.isChecked()),
            # Цензор / Баннер
            "censor_input": ce.input_vid.text(),
            "censor_output": ce.out_vid.text(),
            "censor_swears": ce.swears_file.text(),
            "single_vid": ov.input_vid.text(),
            "single_out": ov.out_vid.text(),
            "single_overlay_file": ov.png_file.text(),
            "single_x": str(sx), "single_y": str(sy), "single_w": str(sw_), "single_h": str(sh_),
        }
        try:
            tmp = _studio_cfg.CONFIG_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=4)
            os.replace(tmp, _studio_cfg.CONFIG_FILE)
        except Exception as e:
            self.log(f"[СИСТЕМА] Ошибка сохранения настроек: {e}")

    def load_settings(self) -> None:
        self._loading_settings = True
        try:
            self._load_settings_impl()
        finally:
            self._loading_settings = False

    def _load_settings_impl(self) -> None:
        cfg = {}
        if os.path.exists(_studio_cfg.CONFIG_FILE):
            try:
                with open(_studio_cfg.CONFIG_FILE, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            except Exception as e:
                self.log(f"[СИСТЕМА] Не удалось прочитать конфиг: {e}")

        def _i(key, default):
            try:
                return int(float(cfg.get(key, default)))
            except Exception:
                return int(default)

        m = self.tab_montage
        r = self.tab_react
        cl = self.tab_clips
        sh = self.tab_shorts
        ce = self.tab_censor
        ov = self.tab_overlay
        ad = self.tab_ad
        ds = self.tab_desc
        cj = self.tab_chat_json

        self.sw_keep_awake.setChecked(bool(cfg.get("keep_awake", True)))
        saved_asr = str(cfg.get("asr_engine", "tinyasr") or "tinyasr").strip().lower()
        if saved_asr not in ("tinyasr", "whisper"):
            saved_asr = "tinyasr"
        _studio_cfg.ASR_ENGINE = saved_asr
        asr_idx = self.asr_combo.findData(saved_asr)
        if asr_idx >= 0:
            self.asr_combo.setCurrentIndex(asr_idx)
        saved_seamless = bool(cfg.get("seamless_censor", True))
        _studio_cfg.SEAMLESS_CENSOR = saved_seamless
        self.sw_seamless_censor.setChecked(saved_seamless)
        saved_tmp = str(cfg.get("temp_dir") or "").strip()
        if saved_tmp and os.path.isdir(saved_tmp):
            _studio_cfg.TEMP_DIR = saved_tmp
            tempfile.tempdir = saved_tmp
            self.temp_lbl.setText(self._short_path(saved_tmp))
            self.temp_lbl.setToolTip(saved_tmp)
            self.btn_temp.setToolTip(saved_tmp)

        # Вкладка 1: Монтаж
        m.cut_input.setText(cfg.get("cut_input", ""))
        m.cut_chat_vid.setText(cfg.get("cut_chat_vid", ""))
        m.cut_chat_json.setText(cfg.get("cut_chat_json", ""))
        m.cut_output.setText(cfg.get("cut_output", ""))
        m.sw_use_chat.setChecked(bool(cfg.get("use_chat", True)))
        m.chat_coords.set_box_str(cfg.get("chat_x", 35), cfg.get("chat_y", 240), cfg.get("chat_w", 340), cfg.get("chat_h", 550))
        m.sw_use_overlay.setChecked(bool(cfg.get("use_overlay", True)))
        m.overlay_file.setText(cfg.get("overlay_file", "") or find_default_overlay_image())
        m.banner_coords.set_box_str(cfg.get("cut_x", 1580), cfg.get("cut_y", 30), cfg.get("cut_w", 290), cfg.get("cut_h", 70))
        m.sw_use_blur.setChecked(bool(cfg.get("use_blur", False)))
        raw_bz = cfg.get("cut_blur_zones", [])
        m.cut_blur_zones = [
            [int(z[0]), int(z[1]), int(z[2]), int(z[3])]
            for z in (raw_bz if isinstance(raw_bz, list) else [])
            if isinstance(z, (list, tuple)) and len(z) == 4
        ]
        m.refresh_blur_list()

        def_sw = cfg.get("swears_file", "") or find_default_swears_file()
        m.swears_file.setText(def_sw)
        if cfg.get("series_mode", "series") == "single":
            m.rb_single.setChecked(True)
        else:
            m.rb_series.setChecked(True)
        m.start_time.setText(cfg.get("start_time", "00:00:00"))
        m.end_time.setText(cfg.get("end_time", ""))
        for idx, (es, ee) in enumerate(m.map_edits, 1):
            es.setText(cfg.get(f"m{idx}_s", es.text()))
            ee.setText(cfg.get(f"m{idx}_e", ee.text()))
        dm = cfg.get("draft_min", [])
        if isinstance(dm, list):
            for sp, v in zip(m.draft_spins, dm):
                try:
                    sp.setValue(float(v))
                except Exception:
                    pass
        m.cut_slider.setValue(max(20, min(180, _i("cut_duration", 120))))
        m.sw_teaser.setChecked(bool(cfg.get("keep_teaser", True)))
        m.sw_intro.setChecked(bool(cfg.get("keep_intro", True)))
        m.sw_outro.setChecked(bool(cfg.get("keep_outro", True)))
        m.sw_kills.setChecked(bool(cfg.get("keep_kills", True)))
        m.sw_smart.setChecked(bool(cfg.get("smart_fill", False)))
        m.sw_legacy.setChecked(bool(cfg.get("legacy_cutter_mode", True)))
        m.sw_smooth.setChecked(bool(cfg.get("smooth_cuts", True)))
        m.sw_censor.setChecked(bool(cfg.get("censor_after_cut", True)))
        m.audio_delay.setValue(_i("audio_delay", 0))
        m.sw_teaser_cam.setChecked(bool(cfg.get("teaser_cam", False)))
        m.teaser_cam_coords.set_box_str(
            cfg.get("teaser_cam_x", 1520), cfg.get("teaser_cam_y", 720),
            cfg.get("teaser_cam_w", 400), cfg.get("teaser_cam_h", 300),
        )
        m.sw_custom_intro.setChecked(bool(cfg.get("custom_intro", False)))
        m.custom_intro_file.setText(cfg.get("custom_intro_file", ""))
        m.sw_ad_cut.setChecked(bool(cfg.get("ad_cut_on", False)))
        m.ad_cut_file.setText(cfg.get("ad_cut_file", ""))
        m.ad_cut_time.setText(cfg.get("ad_cut_time", "01:00"))
        m.sw_tg_full.setChecked(bool(cfg.get("tg_full_maps", False)))
        if cfg.get("tg_full_limit") in ("2 ГБ", "4 ГБ (Premium)", "Не резать"):
            m.tg_limit.setCurrentText(cfg["tg_full_limit"])

        # Вкладка 2: Реакции
        r.react_input.setText(cfg.get("react_input", ""))
        r.react_chat_vid.setText(cfg.get("react_chat_vid", ""))
        r.react_output.setText(cfg.get("react_output", ""))
        r.sw_chat.setChecked(bool(cfg.get("react_use_chat", True)))
        r.chat_coords.set_box_str(cfg.get("react_chat_x", 35), cfg.get("react_chat_y", 240), cfg.get("react_chat_w", 340), cfg.get("react_chat_h", 550))
        r.sw_overlay.setChecked(bool(cfg.get("react_use_overlay", True)))
        r.overlay_file.setText(cfg.get("react_overlay_file", "") or find_default_overlay_image())
        r.banner_coords.set_box_str(cfg.get("react_x", 1580), cfg.get("react_y", 30), cfg.get("react_w", 290), cfg.get("react_h", 70))
        r.clear_fragments()
        frags = cfg.get("react_fragments") or [{"start": "00:00:00", "end": ""}]
        for fr in frags:
            r.add_fragment(fr.get("start", ""), fr.get("end", ""))
        rmode = cfg.get("react_mode", "")
        if rmode in ReactTab.MODES:
            r.mode_combo.setCurrentText(rmode)
        r.sw_donations.setChecked(bool(cfg.get("react_cut_donations", True)))
        r.max_pause.setValue(max(3, min(60, _i("react_max_pause", 10))))

        # Вкладка 3: Клипы
        cl.channel.setText(cfg.get("clips_channel", "daxak"))
        if cfg.get("clips_period") in ClipsTab.PERIODS:
            cl.period.setCurrentText(cfg["clips_period"])
        cl.count.setValue(max(3, min(40, _i("clips_count", 15))))
        if cfg.get("clips_out"):
            cl.out_file.setText(cfg["clips_out"])
        cl.sw_titles.setChecked(bool(cfg.get("clips_titles", True)))
        if cfg.get("clips_title_anim") in CLIP_TITLE_ANIMS:
            cl.title_anim.setCurrentText(cfg["clips_title_anim"])
        cl.sw_fade.setChecked(bool(cfg.get("clips_fade", True)))
        cl.sw_censor.setChecked(bool(cfg.get("clips_censor", True)))
        cl.swears_file.setText(cfg.get("clips_swears", "") or def_sw)
        cl.sw_overlay.setChecked(bool(cfg.get("clips_overlay", True)))
        cl.sw_manual.setChecked(bool(cfg.get("clips_blur_manual", False)))
        cl.blur1.set_box_str(cfg.get("clips_blur_x", 1520), cfg.get("clips_blur_y", 25), cfg.get("clips_blur_w", 360), cfg.get("clips_blur_h", 95))
        cl.sw_blur2.setChecked(bool(cfg.get("clips_blur2_on", False)))
        cl.blur2.set_box_str(cfg.get("clips_blur2_x", 40), cfg.get("clips_blur2_y", 940), cfg.get("clips_blur2_w", 320), cfg.get("clips_blur2_h", 90))
        cl.blur_ref_w = _i("clips_blur_ref_w", 1920)
        cl.blur_ref_h = _i("clips_blur_ref_h", 1080)

        # Вкладка 4: Shorts
        sh.input_vid.setText(cfg.get("shorts_input", ""))
        if cfg.get("shorts_out_dir"):
            sh.out_dir.setText(cfg["shorts_out_dir"])
        sh.cam1.set_box_str(cfg.get("shorts_cam_x", 1520), cfg.get("shorts_cam_y", 720), cfg.get("shorts_cam_w", 400), cfg.get("shorts_cam_h", 300))
        sh.sw_cam2.setChecked(bool(cfg.get("shorts_cam2_on", False)))
        sh.cam2.set_box_str(cfg.get("shorts_cam2_x", 0), cfg.get("shorts_cam2_y", 720), cfg.get("shorts_cam2_w", 400), cfg.get("shorts_cam2_h", 300))
        sh.count.setValue(max(1, min(15, _i("shorts_count", 5))))
        sh.dur_slider.setValue(max(15, min(55, _i("shorts_duration", 30))))
        sh.sw_censor.setChecked(bool(cfg.get("shorts_censor", True)))
        sh.swears_file.setText(cfg.get("shorts_swears", "") or def_sw)
        sh.sw_ad.setChecked(bool(cfg.get("shorts_ad", False)))
        sh.ad_file.setText(cfg.get("shorts_ad_file", ""))
        sh.sw_smart.setChecked(bool(cfg.get("shorts_smart", False)))

        # Вкладки 5, 6, 7, 8, 9
        ce.input_vid.setText(cfg.get("censor_input", ""))
        ce.out_vid.setText(cfg.get("censor_output", ""))
        ce.swears_file.setText(cfg.get("censor_swears", "") or def_sw)

        ov.input_vid.setText(cfg.get("single_vid", ""))
        ov.out_vid.setText(cfg.get("single_out", ""))
        ov.png_file.setText(cfg.get("single_overlay_file", "") or find_default_overlay_image())
        ov.coords.set_box_str(cfg.get("single_x", 1580), cfg.get("single_y", 30), cfg.get("single_w", 290), cfg.get("single_h", 70))

        ad.src_vid.setText(cfg.get("ad_src", ""))
        ad.ad_vid.setText(cfg.get("ad_file", ""))
        ad.out_vid.setText(cfg.get("ad_out", ""))
        ad.ad_time.setText(cfg.get("ad_time", "01:00.000"))

        ds.desc_video.setText(cfg.get("desc_video", ""))
        ds.desc_out.setText(cfg.get("desc_out", ""))
        ds.api_key.setText(_unprotect_secret(cfg.get("deepseek_key", "")))
        ds.context_edit.setText(cfg.get("desc_context", ""))
        ds.sw_yt.setChecked(bool(cfg.get("desc_do_yt", True)))
        ds.sw_tg.setChecked(bool(cfg.get("desc_do_tg", True)))
        ds.sw_polls.setChecked(bool(cfg.get("desc_do_polls", True)))
        ds.sw_thumb.setChecked(bool(cfg.get("desc_do_thumb", True)))
        ds.thumb_cam.set_box_str(
            cfg.get("thumb_cam_x", cfg.get("teaser_cam_x", 262)),
            cfg.get("thumb_cam_y", cfg.get("teaser_cam_y", 780)),
            cfg.get("thumb_cam_w", cfg.get("teaser_cam_w", 503)),
            cfg.get("thumb_cam_h", cfg.get("teaser_cam_h", 300)),
        )
        ds.thumb_count.setValue(max(1, min(12, _i("thumb_count", 5))))
        ds.sw_thumb_cutout.setChecked(bool(cfg.get("thumb_cutout", True)))

        cj.json_in.setText(cfg.get("chat_json_in", ""))
        cj.vid_out.setText(cfg.get("chat_json_out", ""))
        cj.w_spin.setValue(max(160, _i("chat_json_w", 400)))
        cj.h_spin.setValue(max(160, _i("chat_json_h", 650)))
        cj.font_spin.setValue(max(10, _i("chat_json_font", 20)))
        if str(cfg.get("chat_json_fps", "15")) in ("10", "15", "30"):
            cj.fps_combo.setCurrentText(str(cfg.get("chat_json_fps", "15")))
        cj.sw_emotes.setChecked(bool(cfg.get("chat_json_emotes", True)))
        cj.sw_anim.setChecked(bool(cfg.get("chat_json_anim", True)))
        cj.sw_outline.setChecked(bool(cfg.get("chat_json_outline", True)))
        cj.sw_autofill.setChecked(bool(cfg.get("chat_json_autofill", True)))

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._busy:
            ans = QtWidgets.QMessageBox.question(
                self, "Задача ещё выполняется",
                "Сейчас идёт обработка видео. Остановить её и закрыть программу?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if ans != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
            request_cancel()
        self.save_settings()
        self._set_keep_awake(False)
        if getattr(self, "_log_fh", None):
            try:
                self._log_fh.close()
            except Exception:
                pass
        event.accept()


def main() -> int:
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Dota 2 Studio")
    apply_app_theme(app)
    win = DotaStudioWindow()
    win.show()
    return app.exec()
