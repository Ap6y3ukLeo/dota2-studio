"""Вкладки 2–9 для Qt6-интерфейса: Реакции, Клипы, Shorts, Цензура, Баннер, Реклама, Описание, Чат (JSON)."""
import os
import threading

from PySide6 import QtCore, QtGui, QtWidgets

from studio.chat_render import render_transparent_chat_preview
from studio.clips import CLIP_TITLE_ANIMS
from studio.config import PIL_AVAILABLE, parse_time_str
from studio.speech import asr_available
from studio.pipelines import (
    run_ad_insert_pipeline,
    run_censor_only_pipeline,
    run_chat_json_pipeline,
    run_clips_pipeline,
    run_desc_pipeline,
    run_react_pipeline,
    run_shorts_pipeline,
    run_single_overlay_pipeline,
    run_thumbnails_pipeline,
)
from .roi_dialog import _pil_to_qpixmap
from .theme import enable_windows_dark_titlebar
from .widgets import (
    CoordsRow,
    FilePickerRow,
    SectionCard,
    ToggleSwitch,
    make_scrollable_page,
    make_time_edit,
)

if PIL_AVAILABLE:
    from PIL import Image, ImageDraw


# ===================== ВКЛАДКА 2: РЕАКЦИИ / КЕЙСЫ / IRL =====================
class ReactTab(QtWidgets.QWidget):
    MODES = [
        "🎬 Реакция на видео (100% сохранение видео без пропусков)",
        "🎁 Открытие сундуков / кейсов (Динамично, без пауз)",
        "💬 Разговоры / Подкаст (Удаление донатов и затиший)",
    ]

    def __init__(self, app_win, parent=None):
        super().__init__(parent)
        self.app = app_win
        self.frag_rows: list[dict] = []

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, lay = make_scrollable_page(
            "Реакции / Кейсы / IRL",
            "Склейка нескольких отрезков стрима с наложением чата, закрытием баннера, вырезанием пауз и донатов.",
        )
        outer.addWidget(page)

        c_files = SectionCard("Файлы")
        self.react_input = FilePickerRow("Видео стрима:", "open", "Видео (*.mp4 *.mkv *.avi *.ts *.flv);;Все (*.*)")
        self.react_input.pathChanged.connect(self._on_input)
        c_files.add_widget(self.react_input)
        self.react_chat_vid = FilePickerRow("Видео чата (опц.):", "open", "Видео (*.mov *.webm *.mp4 *.mkv);;Все (*.*)")
        self.react_chat_vid.pathChanged.connect(lambda _: self.app.save_settings())
        c_files.add_widget(self.react_chat_vid)
        self.react_output = FilePickerRow("Куда сохранить:", "save", "MP4 видео (*.mp4)")
        self.react_output.pathChanged.connect(lambda _: self.app.save_settings())
        c_files.add_widget(self.react_output)
        lay.addWidget(c_files)

        c_layers = SectionCard("Чат и баннер")
        self.sw_chat = ToggleSwitch("Накладывать чат", True)
        self.chat_coords = CoordsRow("Позиция чата", (35, 240, 340, 550), self.sw_chat)
        self.chat_coords.pickRequested.connect(self._pick_chat)
        c_layers.add_widget(self.chat_coords)

        self.sw_overlay = ToggleSwitch("Закрывать баннер PNG (×1.5)", True)
        self.banner_coords = CoordsRow("Указать баннер", (1580, 30, 290, 70), self.sw_overlay)
        self.banner_coords.pickRequested.connect(self._pick_banner)
        c_layers.add_widget(self.banner_coords)

        self.overlay_file = FilePickerRow("Файл PNG:", "open", "PNG (*.png);;Все (*.*)")
        self.overlay_file.pathChanged.connect(lambda _: self.app.save_settings())
        c_layers.add_widget(self.overlay_file)
        lay.addWidget(c_layers)

        c_frags = SectionCard("Отрезки времени (фрагменты)")
        btn_add = QtWidgets.QPushButton("+ Добавить фрагмент")
        btn_add.clicked.connect(lambda: self.add_fragment("", ""))
        btn_full = QtWidgets.QPushButton("Весь файл")
        btn_full.clicked.connect(lambda: self.add_fragment("00:00:00", ""))
        c_frags.add_header_widget(btn_full)
        c_frags.add_header_widget(btn_add)

        self.frags_container = QtWidgets.QVBoxLayout()
        self.frags_container.setSpacing(6)
        c_frags.add_layout(self.frags_container)
        lay.addWidget(c_frags)

        c_mode = SectionCard("Режим контента")
        m_row = QtWidgets.QHBoxLayout()
        m_row.addWidget(QtWidgets.QLabel("Тип контента:"))
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(self.MODES)
        m_row.addWidget(self.mode_combo, 1)
        c_mode.add_layout(m_row)

        p_row = QtWidgets.QHBoxLayout()
        self.sw_donations = ToggleSwitch("Вырезать чтение донатов во время пауз", True)
        p_row.addWidget(self.sw_donations)
        p_row.addStretch(1)
        p_row.addWidget(QtWidgets.QLabel("Макс. пауза (сек):"))
        self.max_pause = QtWidgets.QSpinBox()
        self.max_pause.setRange(3, 60)
        self.max_pause.setValue(10)
        self.max_pause.setFixedWidth(72)
        p_row.addWidget(self.max_pause)
        c_mode.add_layout(p_row)
        lay.addWidget(c_mode)

        self.btn_run = QtWidgets.QPushButton("Смонтировать все фрагменты")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.start_pipeline)
        lay.addWidget(self.btn_run)
        lay.addStretch(1)

    def _on_input(self, fn: str) -> None:
        if fn:
            d, b = os.path.split(fn)
            name, _ = os.path.splitext(b)
            self.react_output.setText(os.path.normpath(os.path.join(d, f"{name}_REACT.mp4")))
            self.app.save_settings()

    def _pick_chat(self) -> None:
        res = self.app.open_roi_picker(self.react_input.text(), "Позиция чата (Реакции)", initial_box=self.chat_coords.box())
        if res:
            self.chat_coords.set_box(*res[0])
            self.sw_chat.setChecked(True)
            self.app.save_settings()

    def _pick_banner(self) -> None:
        res = self.app.open_roi_picker(self.react_input.text(), "Позиция баннера (Реакции)", initial_box=self.banner_coords.box())
        if res:
            self.banner_coords.set_box(*res[0])
            self.sw_overlay.setChecked(True)
            self.app.save_settings()

    def add_fragment(self, start_str="00:00:00", end_str="") -> None:
        w = QtWidgets.QWidget()
        r = QtWidgets.QHBoxLayout(w)
        r.setContentsMargins(0, 0, 0, 0)
        r.setSpacing(8)
        idx_lbl = QtWidgets.QLabel(f"Фрагмент #{len(self.frag_rows) + 1}")
        idx_lbl.setObjectName("FieldLabel")
        idx_lbl.setFixedWidth(90)
        es = make_time_edit(start_str, 96, "00:00:00")
        ee = make_time_edit(end_str, 96, "до конца")
        btn_del = QtWidgets.QPushButton("Удалить")
        btn_del.setProperty("variant", "ghost")
        r.addWidget(idx_lbl)
        r.addWidget(QtWidgets.QLabel("С:"))
        r.addWidget(es)
        r.addWidget(QtWidgets.QLabel("По:"))
        r.addWidget(ee)
        r.addStretch(1)
        r.addWidget(btn_del)

        item = {"widget": w, "lbl": idx_lbl, "start": es, "end": ee}
        btn_del.clicked.connect(lambda: self._remove_fragment(item))
        self.frag_rows.append(item)
        self.frags_container.addWidget(w)

    def _remove_fragment(self, item: dict) -> None:
        if item in self.frag_rows:
            self.frag_rows.remove(item)
            item["widget"].setParent(None)
            item["widget"].deleteLater()
            for i, it in enumerate(self.frag_rows, 1):
                it["lbl"].setText(f"Фрагмент #{i}")

    def clear_fragments(self) -> None:
        for it in list(self.frag_rows):
            self._remove_fragment(it)

    def start_pipeline(self) -> None:
        self.app.save_settings()
        vid = self.react_input.text()
        chat_vid = self.react_chat_vid.text()
        out = self.react_output.text()
        sw_file = self.app.tab_montage.swears_file.text()
        png_file = self.overlay_file.text()

        if not vid or not os.path.exists(vid):
            self.app.show_error("Ошибка", "Исходное видео не найдено."); return
        if not out:
            self.app.show_error("Ошибка", "Укажите путь сохранения."); return
        if os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(vid)):
            self.app.show_error("Ошибка", "Путь сохранения совпадает с исходным видео."); return
        if chat_vid and os.path.exists(chat_vid) and os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(chat_vid)):
            self.app.show_error("Ошибка", "Путь сохранения совпадает с видео чата."); return

        parsed = []
        for r in self.frag_rows:
            st = parse_time_str(r["start"].text()) or 0.0
            et = parse_time_str(r["end"].text())
            parsed.append((st, et))
        if not parsed:
            self.app.show_error("Ошибка", "Добавьте хотя бы один фрагмент."); return

        do_chat = self.sw_chat.isChecked() and bool(chat_vid) and os.path.exists(chat_vid)
        do_overlay = self.sw_overlay.isChecked() and bool(png_file) and os.path.exists(png_file)
        do_censor = self.app.tab_montage.sw_censor.isChecked() and bool(sw_file) and os.path.exists(sw_file)

        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(
            target=run_react_pipeline,
            args=(ctx, vid, chat_vid, out, sw_file, png_file, parsed, float(self.max_pause.value()),
                  self.sw_donations.isChecked(), self.mode_combo.currentText(),
                  do_chat, do_overlay, do_censor, self.chat_coords.box(), self.banner_coords.box()),
            daemon=True,
        ).start()

    def set_busy_controls(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)


# ===================== ВКЛАДКА 3: ТОП КЛИПЫ =====================
class ClipsTab(QtWidgets.QWidget):
    PERIODS = ["За месяц (30 дней)", "За неделю (7 дней)", "За все время"]

    def __init__(self, app_win, parent=None):
        super().__init__(parent)
        self.app = app_win
        self.blur_ref_w = 1920
        self.blur_ref_h = 1080

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, lay = make_scrollable_page(
            "Топ клипы Twitch",
            "Скачивание популярных клипов через yt-dlp, титры Apple Liquid Glass, размытие логотипов и цензура.",
        )
        outer.addWidget(page)

        c_src = SectionCard("Источник и сохранение")
        r1 = QtWidgets.QHBoxLayout()
        r1.addWidget(QtWidgets.QLabel("Канал Twitch:"))
        self.channel = QtWidgets.QLineEdit("daxak")
        self.channel.setFixedWidth(150)
        r1.addWidget(self.channel)
        r1.addSpacing(10)
        r1.addWidget(QtWidgets.QLabel("Период:"))
        self.period = QtWidgets.QComboBox()
        self.period.addItems(self.PERIODS)
        r1.addWidget(self.period)
        r1.addSpacing(10)
        r1.addWidget(QtWidgets.QLabel("Клипов:"))
        self.count = QtWidgets.QSpinBox()
        self.count.setRange(3, 40)
        self.count.setValue(15)
        self.count.setFixedWidth(70)
        r1.addWidget(self.count)
        r1.addStretch(1)
        c_src.add_layout(r1)

        self.out_file = FilePickerRow("Сохранить ролик:", "save", "MP4 видео (*.mp4)")
        self.out_file.setText(os.path.abspath("DAXAK_TOP_CLIPS_MONTH.mp4"))
        self.out_file.pathChanged.connect(lambda _: self.app.save_settings())
        c_src.add_widget(self.out_file)
        lay.addWidget(c_src)

        c_style = SectionCard("Оформление, цензура и размытие баннера")
        t_row = QtWidgets.QHBoxLayout()
        self.sw_titles = ToggleSwitch("Анимированное название клипа", True)
        t_row.addWidget(self.sw_titles)
        t_row.addSpacing(14)
        t_row.addWidget(QtWidgets.QLabel("Анимация:"))
        self.title_anim = QtWidgets.QComboBox()
        self.title_anim.addItems(CLIP_TITLE_ANIMS)
        t_row.addWidget(self.title_anim, 1)
        c_style.add_layout(t_row)

        self.sw_fade = ToggleSwitch("Плавный переход между клипами (Smooth Fade)", True)
        c_style.add_widget(self.sw_fade)

        sw_row = QtWidgets.QHBoxLayout()
        self.sw_censor = ToggleSwitch("Заглушать маты (Whisper)", True)
        sw_row.addWidget(self.sw_censor)
        c_style.add_layout(sw_row)
        self.swears_file = FilePickerRow("Словарь матов:", "open", "Словарь (*.txt);;Все (*.*)")
        self.swears_file.pathChanged.connect(lambda fn: (self.app.sync_swears_paths(fn), self.app.save_settings()))
        c_style.add_widget(self.swears_file)

        b_row = QtWidgets.QHBoxLayout()
        self.sw_overlay = ToggleSwitch("Размывать логотип FONBET", True)
        self.sw_manual = ToggleSwitch("Вручную (выделенная область)", False)
        b_row.addWidget(self.sw_overlay)
        b_row.addSpacing(16)
        b_row.addWidget(self.sw_manual)
        b_row.addStretch(1)
        c_style.add_layout(b_row)

        self.blur1 = CoordsRow("Выделить 1-ю...", (1520, 25, 360, 95))
        self.blur1.pickRequested.connect(lambda: self._pick_blur(1))
        c_style.add_widget(self.blur1)

        self.sw_blur2 = ToggleSwitch("2-я зона", False)
        self.blur2 = CoordsRow("Выделить 2-ю...", (40, 940, 320, 90), self.sw_blur2)
        self.blur2.pickRequested.connect(lambda: self._pick_blur(2))
        c_style.add_widget(self.blur2)
        lay.addWidget(c_style)

        self.btn_run = QtWidgets.QPushButton("Скачать клипы и собрать подборку")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.start_pipeline)
        lay.addWidget(self.btn_run)
        lay.addStretch(1)

    def _pick_blur(self, slot: int) -> None:
        vp = self.app.tab_montage.cut_input.text()
        if not vp or not os.path.exists(vp):
            vp, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Выберите образец видео/клипа для выделения зоны", "", "Видео (*.mp4 *.mkv *.mov *.ts);;Все (*.*)"
            )
            if not vp:
                return
        overlays = []
        b1 = self.blur1.box()
        if b1[2] > 10 and b1[3] > 10:
            overlays.append((*b1, "#F59E0B", "ЗОНА 1"))
        if self.sw_blur2.isChecked():
            b2 = self.blur2.box()
            if b2[2] > 10 and b2[3] > 10:
                overlays.append((*b2, "#06B6D4", "ЗОНА 2"))
        res = self.app.open_roi_picker(vp, f"Зона размытия #{slot} (Клипы)", overlays=overlays)
        if res:
            box, (fw, fh) = res
            self.blur_ref_w, self.blur_ref_h = fw, fh
            if slot == 1:
                self.blur1.set_box(*box)
                self.sw_manual.setChecked(True)
            else:
                self.blur2.set_box(*box)
                self.sw_blur2.setChecked(True)
            self.sw_overlay.setChecked(True)
            self.app.save_settings()

    def start_pipeline(self) -> None:
        self.app.save_settings()
        ch = self.channel.text().strip() or "daxak"
        out = self.out_file.text()
        if not out:
            self.app.show_error("Ошибка", "Укажите путь сохранения."); return
        period = self.period.currentText()
        range_code = "7d" if "недел" in period else ("all" if "все время" in period else "30d")
        do_censor = self.sw_censor.isChecked()
        sw_file = self.swears_file.text()
        if do_censor and asr_available() and (not sw_file or not os.path.exists(sw_file)):
            self.app.show_error("Ошибка", "Словарь матов не найден."); return

        manual_boxes, extra_boxes = [], []
        if self.sw_overlay.isChecked() and self.sw_manual.isChecked():
            manual_boxes.append(self.blur1.box())
        if self.sw_overlay.isChecked() and self.sw_blur2.isChecked():
            (manual_boxes if manual_boxes else extra_boxes).append(self.blur2.box())

        out_dir = os.path.dirname(os.path.abspath(out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(
            target=run_clips_pipeline,
            args=(ctx, ch, range_code, self.count.value(), out, self.sw_titles.isChecked(),
                  self.title_anim.currentText(), self.sw_fade.isChecked(), do_censor, sw_file,
                  self.sw_overlay.isChecked(), manual_boxes, extra_boxes, (self.blur_ref_w, self.blur_ref_h)),
            daemon=True,
        ).start()

    def set_busy_controls(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)


# ===================== ВКЛАДКА 4: SHORTS (9:16) =====================
class ShortsTab(QtWidgets.QWidget):
    def __init__(self, app_win, parent=None):
        super().__init__(parent)
        self.app = app_win

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, lay = make_scrollable_page(
            "Shorts / TikTok (9:16)",
            "Вертикальная нарезка с 1 или 2 вебками сверху, умным отбором через DeepSeek и рекламной вставкой.",
        )
        outer.addWidget(page)

        c_files = SectionCard("Файлы")
        self.input_vid = FilePickerRow("Исходное видео:", "open", "Видео (*.mp4 *.mkv *.avi *.mov);;Все (*.*)")
        self.input_vid.pathChanged.connect(lambda _: self.app.save_settings())
        c_files.add_widget(self.input_vid)
        self.out_dir = FilePickerRow("Папка для Shorts:", "dir", button_text="Выбрать...")
        self.out_dir.setText(os.path.abspath("Shorts_Result"))
        self.out_dir.pathChanged.connect(lambda _: self.app.save_settings())
        c_files.add_widget(self.out_dir)
        lay.addWidget(c_files)

        c_cam = SectionCard("Вебка сверху", "При 1 вебке — 1080×600; при 2 вебках — рядом по 540×600.")
        self.cam1 = CoordsRow("Вебка 1 на кадре", (1520, 720, 400, 300))
        self.cam1.pickRequested.connect(lambda: self._pick_cam(1))
        c_cam.add_widget(self.cam1)

        self.sw_cam2 = ToggleSwitch("Вторая вебка", False)
        self.cam2 = CoordsRow("Вебка 2 на кадре", (0, 720, 400, 300), self.sw_cam2)
        self.cam2.pickRequested.connect(lambda: self._pick_cam(2))
        c_cam.add_widget(self.cam2)
        lay.addWidget(c_cam)

        c_params = SectionCard("Параметры нарезки")
        r1 = QtWidgets.QHBoxLayout()
        r1.addWidget(QtWidgets.QLabel("Количество роликов:"))
        self.count = QtWidgets.QSpinBox()
        self.count.setRange(1, 15)
        self.count.setValue(5)
        self.count.setFixedWidth(70)
        r1.addWidget(self.count)
        r1.addSpacing(18)
        self.dur_lbl = QtWidgets.QLabel("Длина: 30 сек")
        self.dur_lbl.setStyleSheet("font-weight: 600;")
        r1.addWidget(self.dur_lbl)
        self.dur_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.dur_slider.setRange(15, 55)
        self.dur_slider.setValue(30)
        self.dur_slider.valueChanged.connect(lambda v: self.dur_lbl.setText(f"Длина: {v} сек"))
        r1.addWidget(self.dur_slider, 1)
        c_params.add_layout(r1)

        self.sw_censor = ToggleSwitch("Заглушать маты (Whisper)", True)
        c_params.add_widget(self.sw_censor)
        self.swears_file = FilePickerRow("Словарь матов:", "open", "Словарь (*.txt);;Все (*.*)")
        self.swears_file.pathChanged.connect(lambda fn: (self.app.sync_swears_paths(fn), self.app.save_settings()))
        c_params.add_widget(self.swears_file)

        self.sw_smart = ToggleSwitch("Отбирать лучшие моменты через DeepSeek (по расшифровке)", False)
        c_params.add_widget(self.sw_smart)
        lay.addWidget(c_params)

        c_ad = SectionCard("Реклама в Shorts (хромакей или вставка с паузой)")
        self.sw_ad = ToggleSwitch("Вставлять рекламный ролик в каждый Shorts", False)
        c_ad.add_widget(self.sw_ad)
        self.ad_file = FilePickerRow("Рекламный ролик:", "open", "Видео (*.mp4 *.mov *.mkv *.webm);;Все (*.*)")
        self.ad_file.pathChanged.connect(lambda fn: (self.sw_ad.setChecked(True) if fn else None, self.app.save_settings()))
        c_ad.add_widget(self.ad_file)
        lay.addWidget(c_ad)

        self.btn_run = QtWidgets.QPushButton("Нарезать вертикальные Shorts (9:16)")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.start_pipeline)
        lay.addWidget(self.btn_run)
        lay.addStretch(1)

    def _pick_cam(self, slot: int) -> None:
        vp = self.input_vid.text() or self.app.tab_montage.cut_input.text()
        overlays = [(*self.cam1.box(), "#10B981", "CAM 1")]
        if self.sw_cam2.isChecked():
            overlays.append((*self.cam2.box(), "#06B6D4", "CAM 2"))
        init_b = self.cam2.box() if slot == 2 else self.cam1.box()
        res = self.app.open_roi_picker(vp, f"Выделите вебку {slot} (Shorts)", overlays=overlays, initial_box=init_b)
        if res:
            if slot == 2:
                self.cam2.set_box(*res[0])
                self.sw_cam2.setChecked(True)
            else:
                self.cam1.set_box(*res[0])
            self.app.save_settings()

    def start_pipeline(self) -> None:
        self.app.save_settings()
        vid = self.input_vid.text()
        out_dir = self.out_dir.text()
        if not vid or not os.path.exists(vid):
            self.app.show_error("Ошибка", "Выберите исходное видео."); return
        ad = self.ad_file.text() if self.sw_ad.isChecked() else ""
        if ad and not os.path.exists(ad):
            self.app.show_error("Ошибка", "Файл рекламы не найден."); return
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(
            target=run_shorts_pipeline,
            args=(ctx, vid, out_dir, self.cam1.box(), self.cam2.box(), self.sw_cam2.isChecked(),
                  self.count.value(), self.dur_slider.value(), self.sw_smart.isChecked(),
                  self.sw_censor.isChecked(), self.swears_file.text(), ad),
            daemon=True,
        ).start()

    def set_busy_controls(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)


# ===================== ВКЛАДКА 5: ЦЕНЗУРА =====================
class CensorTab(QtWidgets.QWidget):
    def __init__(self, app_win, parent=None):
        super().__init__(parent)
        self.app = app_win
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, lay = make_scrollable_page(
            "Цензура матов",
            "Отдельное глушение ненормативной лексики в любом видео без перекодирования видеодорожки.",
        )
        outer.addWidget(page)

        c = SectionCard("Файлы и словарь")
        self.input_vid = FilePickerRow("Видео:", "open", "Видео (*.mp4 *.mkv *.avi *.mov);;Все (*.*)")
        self.input_vid.pathChanged.connect(self._on_in)
        c.add_widget(self.input_vid)
        self.out_vid = FilePickerRow("Куда сохранить:", "save", "MP4 видео (*.mp4)")
        self.out_vid.pathChanged.connect(lambda _: self.app.save_settings())
        c.add_widget(self.out_vid)
        self.swears_file = FilePickerRow("Словарь матов:", "open", "Словарь (*.txt);;Все (*.*)")
        self.swears_file.pathChanged.connect(lambda fn: (self.app.sync_swears_paths(fn), self.app.save_settings()))
        c.add_widget(self.swears_file)
        lay.addWidget(c)

        self.btn_run = QtWidgets.QPushButton("Заглушить маты в видео")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.start_pipeline)
        lay.addWidget(self.btn_run)
        lay.addStretch(1)

    def _on_in(self, fn: str) -> None:
        if fn:
            d, b = os.path.split(fn)
            name, _ = os.path.splitext(b)
            self.out_vid.setText(os.path.normpath(os.path.join(d, f"{name}_MUTED.mp4")))
            self.app.save_settings()

    def start_pipeline(self) -> None:
        self.app.save_settings()
        inp, out, sw = self.input_vid.text(), self.out_vid.text(), self.swears_file.text()
        if not inp or not out or not sw:
            self.app.show_error("Ошибка", "Заполните все поля."); return
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(target=run_censor_only_pipeline, args=(ctx, inp, out, sw), daemon=True).start()

    def set_busy_controls(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)


# ===================== ВКЛАДКА 6: БАННЕР =====================
class OverlayTab(QtWidgets.QWidget):
    def __init__(self, app_win, parent=None):
        super().__init__(parent)
        self.app = app_win
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, lay = make_scrollable_page(
            "Закрыть баннер (PNG)",
            "Наложение картинки поверх выбранного участка кадра (автоматическое увеличение ×1.5 по центру).",
        )
        outer.addWidget(page)

        c = SectionCard("Файлы и позиция")
        self.input_vid = FilePickerRow("Исходное видео:", "open", "Видео (*.mp4 *.mkv *.avi *.mov);;Все (*.*)")
        self.input_vid.pathChanged.connect(self._on_in)
        c.add_widget(self.input_vid)
        self.out_vid = FilePickerRow("Куда сохранить:", "save", "MP4 видео (*.mp4)")
        self.out_vid.pathChanged.connect(lambda _: self.app.save_settings())
        c.add_widget(self.out_vid)
        self.png_file = FilePickerRow("Картинка PNG:", "open", "PNG (*.png);;Все (*.*)")
        self.png_file.pathChanged.connect(lambda _: self.app.save_settings())
        c.add_widget(self.png_file)
        self.coords = CoordsRow("Указать баннер на кадре", (1580, 30, 290, 70))
        self.coords.pickRequested.connect(self._pick)
        c.add_widget(self.coords)
        lay.addWidget(c)

        self.btn_run = QtWidgets.QPushButton("Закрыть баннер картинкой (×1.5)")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.start_pipeline)
        lay.addWidget(self.btn_run)
        lay.addStretch(1)

    def _on_in(self, fn: str) -> None:
        if fn:
            d, b = os.path.split(fn)
            name, _ = os.path.splitext(b)
            self.out_vid.setText(os.path.normpath(os.path.join(d, f"{name}_OVERLAY.mp4")))
            self.app.save_settings()

    def _pick(self) -> None:
        res = self.app.open_roi_picker(self.input_vid.text(), "Укажите баннер", initial_box=self.coords.box())
        if res:
            self.coords.set_box(*res[0])
            self.app.save_settings()

    def start_pipeline(self) -> None:
        self.app.save_settings()
        vid, out, png = self.input_vid.text(), self.out_vid.text(), self.png_file.text()
        if not vid or not out or not png:
            self.app.show_error("Ошибка", "Заполните все поля."); return
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(
            target=run_single_overlay_pipeline,
            args=(ctx, vid, out, png, self.coords.box()),
            daemon=True,
        ).start()

    def set_busy_controls(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)


# ===================== ВКЛАДКА 7: ВСТАВКА РЕКЛАМЫ =====================
class AdTab(QtWidgets.QWidget):
    def __init__(self, app_win, parent=None):
        super().__init__(parent)
        self.app = app_win
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, lay = make_scrollable_page(
            "Вставка рекламы",
            "Врезка рекламного ролика в готовое видео на точном тайминге (с автоматическим сдвигом файла таймкодов).",
        )
        outer.addWidget(page)

        c = SectionCard("Файлы и тайминг")
        self.src_vid = FilePickerRow("Исходное видео:", "open", "Видео (*.mp4 *.mkv *.mov *.avi);;Все (*.*)")
        self.src_vid.pathChanged.connect(self._on_in)
        c.add_widget(self.src_vid)
        self.ad_vid = FilePickerRow("Рекламный ролик:", "open", "Видео (*.mp4 *.mov *.mkv);;Все (*.*)")
        self.ad_vid.pathChanged.connect(lambda _: self.app.save_settings())
        c.add_widget(self.ad_vid)
        self.out_vid = FilePickerRow("Куда сохранить:", "save", "MP4 видео (*.mp4)")
        self.out_vid.pathChanged.connect(lambda _: self.app.save_settings())
        c.add_widget(self.out_vid)

        t_row = QtWidgets.QHBoxLayout()
        t_row.addWidget(QtWidgets.QLabel("Вставить на:"))
        self.ad_time = make_time_edit("01:00.000", 120, "01:00.000")
        self.ad_time.textChanged.connect(self._update_hint)
        t_row.addWidget(self.ad_time)
        self.time_hint = QtWidgets.QLabel("")
        t_row.addWidget(self.time_hint)
        t_row.addStretch(1)
        c.add_layout(t_row)
        self._update_hint()
        lay.addWidget(c)

        self.btn_run = QtWidgets.QPushButton("Вставить рекламу")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.start_pipeline)
        lay.addWidget(self.btn_run)
        lay.addStretch(1)

    def _on_in(self, fn: str) -> None:
        if fn:
            d, b = os.path.split(fn)
            name, _ = os.path.splitext(b)
            self.out_vid.setText(os.path.normpath(os.path.join(d, f"{name}_WITH_AD.mp4")))
            self.app.save_settings()

    def _update_hint(self) -> None:
        t = parse_time_str(self.ad_time.text())
        if t is None:
            self.time_hint.setText("Формат не распознан (пример: 01:00.5 или 60.5)")
            self.time_hint.setStyleSheet("color:#F87171;")
        else:
            self.time_hint.setText(f"= {t:.3f} с")
            self.time_hint.setStyleSheet("color:#34D399;")

    def start_pipeline(self) -> None:
        self.app.save_settings()
        src, ad, out = self.src_vid.text(), self.ad_vid.text(), self.out_vid.text()
        if not src or not os.path.exists(src):
            self.app.show_error("Ошибка", "Выберите исходное видео."); return
        if not ad or not os.path.exists(ad):
            self.app.show_error("Ошибка", "Выберите рекламный ролик."); return
        if not out:
            self.app.show_error("Ошибка", "Укажите куда сохранить."); return
        at = parse_time_str(self.ad_time.text())
        if at is None:
            self.app.show_error("Ошибка", "Неверный формат тайминга."); return
        out_dir = os.path.dirname(os.path.abspath(out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(target=run_ad_insert_pipeline, args=(ctx, src, ad, out, at), daemon=True).start()

    def set_busy_controls(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)


# ===================== ВКЛАДКА 8: ОПИСАНИЕ / DEEPSEEK =====================
class DescTab(QtWidgets.QWidget):
    def __init__(self, app_win, parent=None):
        super().__init__(parent)
        self.app = app_win
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, lay = make_scrollable_page(
            "Описание и посты (DeepSeek)",
            "Одна расшифровка Whisper для всех текстов: описание YouTube, пост в Telegram, опросы с таймингами и промпт для превью.",
        )
        outer.addWidget(page)

        c_vid = SectionCard("Готовый ролик")
        self.desc_video = FilePickerRow("Видео:", "open", "Видео (*.mp4 *.mkv *.mov);;Все (*.*)")
        self.desc_video.pathChanged.connect(self._on_in)
        c_vid.add_widget(self.desc_video)
        self.desc_out = FilePickerRow("Файл описания:", "save", "Текстовый файл (*.txt)")
        self.desc_out.pathChanged.connect(lambda _: self.app.save_settings())
        c_vid.add_widget(self.desc_out)
        lay.addWidget(c_vid)

        c_key = SectionCard("API-ключ DeepSeek", "Хранится локально в studio_config.json с шифрованием Windows DPAPI.")
        kr = QtWidgets.QHBoxLayout()
        self.api_key = QtWidgets.QLineEdit()
        self.api_key.setEchoMode(QtWidgets.QLineEdit.Password)
        self.api_key.setPlaceholderText("sk-...")
        kr.addWidget(self.api_key, 1)
        self.sw_show_key = ToggleSwitch("Показать", False)
        self.sw_show_key.toggled.connect(
            lambda st: self.api_key.setEchoMode(QtWidgets.QLineEdit.Normal if st else QtWidgets.QLineEdit.Password)
        )
        kr.addWidget(self.sw_show_key)
        c_key.add_layout(kr)
        lay.addWidget(c_key)

        c_gen = SectionCard("Что сгенерировать")
        g = QtWidgets.QGridLayout()
        g.setHorizontalSpacing(22)
        g.setVerticalSpacing(8)
        self.sw_yt = ToggleSwitch("Описание для YouTube", True)
        self.sw_tg = ToggleSwitch("Пост в Telegram", True)
        self.sw_polls = ToggleSwitch("Опросы с таймингами", True)
        self.sw_thumb = ToggleSwitch("Промпт для превью", True)
        g.addWidget(self.sw_yt, 0, 0)
        g.addWidget(self.sw_tg, 0, 1)
        g.addWidget(self.sw_polls, 1, 0)
        g.addWidget(self.sw_thumb, 1, 1)
        c_gen.add_layout(g)

        cr = QtWidgets.QHBoxLayout()
        cr.addWidget(QtWidgets.QLabel("Свои факты (опц.):"))
        self.context_edit = QtWidgets.QLineEdit()
        self.context_edit.setPlaceholderText("Например: сегодня против стрея в 17:30, финал турнира")
        cr.addWidget(self.context_edit, 1)
        c_gen.add_layout(cr)
        lay.addWidget(c_gen)

        self.btn_run = QtWidgets.QPushButton("Сгенерировать тексты")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.start_pipeline)
        lay.addWidget(self.btn_run)

        c_th = SectionCard(
            "Заготовки для превью: эмоции с вебки + вырезка фона PNG",
            "YuNet + EmotiEffLib находят лучшие эмоции стримера (шок, тильт, угар), а нейросеть сразу вырезает фон в прозрачный PNG.",
        )
        self.thumb_cam = CoordsRow("Указать вебку на кадре", (262, 780, 503, 300))
        self.thumb_cam.pickRequested.connect(self._pick_thumb_cam)
        c_th.add_widget(self.thumb_cam)

        th_row = QtWidgets.QHBoxLayout()
        th_row.addWidget(QtWidgets.QLabel("Кадров:"))
        self.thumb_count = QtWidgets.QSpinBox()
        self.thumb_count.setRange(1, 12)
        self.thumb_count.setValue(5)
        self.thumb_count.setFixedWidth(70)
        th_row.addWidget(self.thumb_count)
        th_row.addSpacing(14)
        self.sw_thumb_cutout = ToggleSwitch("Вырезать фон в прозрачный PNG (для Photoshop / Canva)", True)
        th_row.addWidget(self.sw_thumb_cutout)
        th_row.addStretch(1)
        c_th.add_layout(th_row)

        self.btn_run_thumbs = QtWidgets.QPushButton("Найти лучшие эмоции и вырезать в PNG")
        self.btn_run_thumbs.setMinimumHeight(38)
        self.btn_run_thumbs.clicked.connect(self.start_thumbnails)
        c_th.add_widget(self.btn_run_thumbs)
        lay.addWidget(c_th)
        lay.addStretch(1)

    def _on_in(self, fn: str) -> None:
        if fn:
            d, b = os.path.split(fn)
            name, _ = os.path.splitext(b)
            self.desc_out.setText(os.path.normpath(os.path.join(d, f"{name}_описание.txt")))
            self.app.save_settings()

    def start_pipeline(self) -> None:
        self.app.save_settings()
        vid, out = self.desc_video.text(), self.desc_out.text()
        do_yt, do_tg = self.sw_yt.isChecked(), self.sw_tg.isChecked()
        do_polls, do_thumb = self.sw_polls.isChecked(), self.sw_thumb.isChecked()
        if not vid or not os.path.exists(vid):
            self.app.show_error("Ошибка", "Выберите готовый ролик."); return
        if not (do_yt or do_tg or do_polls or do_thumb):
            self.app.show_error("Ошибка", "Выберите хотя бы один тип текста."); return
        if do_yt and not out:
            self.app.show_error("Ошибка", "Укажите путь для файла описания."); return
        if not asr_available():
            self.app.show_error("Ошибка", "Движок распознавания речи (TinyASR / Whisper) не установлен."); return
        key = self.app.get_deepseek_key()
        if not key:
            self.app.show_error("Ошибка", "Укажите API-ключ DeepSeek или переменную DEEPSEEK_API_KEY."); return
        if out:
            out_dir = os.path.dirname(os.path.abspath(out))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(
            target=run_desc_pipeline,
            args=(ctx, vid, out, do_yt, do_tg, do_polls, do_thumb, key, self.context_edit.text().strip(), True),
            daemon=True,
        ).start()

    def _pick_thumb_cam(self) -> None:
        vp = self.desc_video.text() or self.app.tab_montage.cut_input.text()
        res = self.app.open_roi_picker(vp, "Область вебки для поиска эмоций превью", initial_box=self.thumb_cam.box())
        if res:
            self.thumb_cam.set_box(*res[0])
            self.app.save_settings()
            self.app.log(f"[ПРЕВЬЮ/AI] Область вебки задана: X={res[0][0]}, Y={res[0][1]}, {res[0][2]}×{res[0][3]}")

    def start_thumbnails(self) -> None:
        self.app.save_settings()
        vid = self.desc_video.text() or self.app.tab_montage.cut_input.text()
        if not vid or not os.path.exists(vid):
            self.app.show_error("Ошибка", "Выберите видео в поле «Видео» (или в «Монтаже»)."); return
        base = os.path.splitext(os.path.abspath(vid))[0]
        out_dir = base + "_превью_кадры"
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(
            target=run_thumbnails_pipeline,
            args=(ctx, vid, self.thumb_cam.box(), out_dir, self.thumb_count.value(), self.sw_thumb_cutout.isChecked(), True),
            daemon=True,
        ).start()

    def set_busy_controls(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)
        self.btn_run_thumbs.setEnabled(not busy)


# ===================== ВКЛАДКА 9: ПРОЗРАЧНЫЙ ЧАТ (JSON) =====================
class ChatJsonTab(QtWidgets.QWidget):
    def __init__(self, app_win, parent=None):
        super().__init__(parent)
        self.app = app_win
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, lay = make_scrollable_page(
            "Прозрачный чат из JSON",
            "Рендер TwitchDownloader JSON в видео с альфа-каналом (.mov QuickTime RGBA / .webm VP9) с эмоутами 7TV, BTTV, FFZ и Twitch.",
        )
        outer.addWidget(page)

        c_files = SectionCard("Файлы")
        self.json_in = FilePickerRow("JSON чата:", "open", "JSON чата (*.json);;Все (*.*)")
        self.json_in.pathChanged.connect(self._on_in)
        c_files.add_widget(self.json_in)
        self.vid_out = FilePickerRow("Сохранить (.mov/.webm):", "save", "QuickTime RGBA (*.mov);;WebM VP9 Alpha (*.webm)")
        self.vid_out.pathChanged.connect(lambda _: self.app.save_settings())
        c_files.add_widget(self.vid_out)
        lay.addWidget(c_files)

        c_size = SectionCard("Размер, шрифт и диапазон")
        r1 = QtWidgets.QHBoxLayout()
        r1.addWidget(QtWidgets.QLabel("Ширина:"))
        self.w_spin = QtWidgets.QSpinBox(); self.w_spin.setRange(160, 1920); self.w_spin.setValue(400); self.w_spin.setFixedWidth(82)
        r1.addWidget(self.w_spin)
        r1.addSpacing(8)
        r1.addWidget(QtWidgets.QLabel("Высота:"))
        self.h_spin = QtWidgets.QSpinBox(); self.h_spin.setRange(160, 2160); self.h_spin.setValue(650); self.h_spin.setFixedWidth(82)
        r1.addWidget(self.h_spin)
        r1.addSpacing(8)
        r1.addWidget(QtWidgets.QLabel("Шрифт (px):"))
        self.font_spin = QtWidgets.QSpinBox(); self.font_spin.setRange(10, 64); self.font_spin.setValue(20); self.font_spin.setFixedWidth(72)
        r1.addWidget(self.font_spin)
        r1.addSpacing(8)
        r1.addWidget(QtWidgets.QLabel("FPS:"))
        self.fps_combo = QtWidgets.QComboBox(); self.fps_combo.addItems(["10", "15", "30"]); self.fps_combo.setCurrentText("15"); self.fps_combo.setFixedWidth(70)
        r1.addWidget(self.fps_combo)
        r1.addStretch(1)
        c_size.add_layout(r1)

        r2 = QtWidgets.QHBoxLayout()
        r2.addWidget(QtWidgets.QLabel("Отрезок — С:"))
        self.start_ed = make_time_edit("00:00:00", 96)
        r2.addWidget(self.start_ed)
        r2.addSpacing(10)
        r2.addWidget(QtWidgets.QLabel("По:"))
        self.end_ed = make_time_edit("", 96, "весь VOD")
        r2.addWidget(self.end_ed)
        r2.addStretch(1)
        c_size.add_layout(r2)
        lay.addWidget(c_size)

        c_opt = SectionCard("Оформление и эмоуты")
        self.sw_emotes = ToggleSwitch("Эмоуты Twitch + 7TV + BTTV + FFZ (кэшируются локально)", True)
        self.sw_anim = ToggleSwitch("Анимированные эмоуты (GIF / WebP)", True)
        self.sw_outline = ToggleSwitch("Чёрная обводка ников и текста (читаемость поверх игры)", True)
        self.sw_autofill = ToggleSwitch("Сразу подставить готовый файл в «Монтаж → Видео чата»", True)
        for sw in (self.sw_emotes, self.sw_anim, self.sw_outline, self.sw_autofill):
            c_opt.add_widget(sw)
        lay.addWidget(c_opt)

        act = QtWidgets.QHBoxLayout()
        act.setSpacing(10)
        self.btn_preview = QtWidgets.QPushButton("Превью кадра")
        self.btn_preview.setMinimumHeight(40)
        self.btn_preview.clicked.connect(self.preview_chat)
        act.addWidget(self.btn_preview)

        self.btn_run = QtWidgets.QPushButton("Сделать прозрачный чат (.mov)")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.start_pipeline)
        act.addWidget(self.btn_run, 1)
        lay.addLayout(act)
        lay.addStretch(1)

    def _on_in(self, fn: str) -> None:
        if fn:
            d, b = os.path.split(fn)
            name, _ = os.path.splitext(b)
            self.vid_out.setText(os.path.normpath(os.path.join(d, f"{name}_TRANSPARENT.mov")))
            self.app.save_settings()

    def preview_chat(self) -> None:
        jp = self.json_in.text()
        if not jp or not os.path.exists(jp):
            self.app.show_error("Ошибка", "Сначала выберите JSON чата."); return
        if not PIL_AVAILABLE:
            self.app.show_error("Ошибка", "Pillow (PIL) не установлен."); return
        w, h, fs = self.w_spin.value(), self.h_spin.value(), self.font_spin.value()
        use_em, outl = self.sw_emotes.isChecked(), self.sw_outline.isChecked()
        self.btn_preview.setEnabled(False)

        def _work():
            try:
                rgba = render_transparent_chat_preview(
                    jp, width=w, height=h, font_size=fs,
                    use_emotes=use_em, outline=outl, log=self.app.log,
                )
                bg = Image.new("RGBA", (w, h), (38, 42, 52, 255))
                dr = ImageDraw.Draw(bg)
                cell = 16
                for yy in range(0, h, cell):
                    for xx in range(0, w, cell):
                        if ((xx // cell) + (yy // cell)) % 2 == 0:
                            dr.rectangle([xx, yy, xx + cell - 1, yy + cell - 1], fill=(52, 58, 70, 255))
                bg.alpha_composite(rgba)
                pix = _pil_to_qpixmap(bg)

                def _show():
                    dlg = QtWidgets.QDialog(self)
                    dlg.setWindowTitle(f"Превью прозрачного чата ({w}×{h})")
                    enable_windows_dark_titlebar(dlg)
                    dl = QtWidgets.QVBoxLayout(dlg)
                    lbl = QtWidgets.QLabel()
                    lbl.setPixmap(pix)
                    dl.addWidget(lbl)
                    dlg.exec()

                self.app.run_on_ui(_show)
            except Exception as e:
                self.app.log(f"[ЧАТ-JSON] Ошибка превью: {e}")
                self.app.show_error("Ошибка превью", str(e))
            finally:
                self.app.run_on_ui(lambda: self.btn_preview.setEnabled(True))

        threading.Thread(target=_work, daemon=True).start()

    def start_pipeline(self) -> None:
        jp, outp = self.json_in.text(), self.vid_out.text()
        if not jp or not os.path.exists(jp):
            self.app.show_error("Ошибка", "Выберите JSON чата."); return
        if not outp:
            self.app.show_error("Ошибка", "Укажите путь сохранения (.mov или .webm)."); return
        if not PIL_AVAILABLE:
            self.app.show_error("Ошибка", "Pillow (PIL) не установлен."); return

        w = max(160, self.w_spin.value() & ~1)
        h = max(160, self.h_spin.value() & ~1)
        fsize = self.font_spin.value()
        fps = int(self.fps_combo.currentText())
        start_s = parse_time_str(self.start_ed.text()) or 0.0
        end_s = parse_time_str(self.end_ed.text())
        autofill = self.sw_autofill.isChecked()

        out_dir = os.path.dirname(os.path.abspath(outp))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        self.app.save_settings()
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)

        def _on_saved(saved: str):
            if autofill:
                def _fill():
                    self.app.tab_montage.cut_chat_vid.setText(os.path.normpath(saved))
                    self.app.tab_montage.sw_use_chat.setChecked(True)
                    self.app.save_settings()
                self.app.run_on_ui(_fill)

        threading.Thread(
            target=run_chat_json_pipeline,
            args=(ctx, jp, outp, w, h, fsize, fps, start_s, end_s,
                  self.sw_emotes.isChecked(), self.sw_anim.isChecked(), self.sw_outline.isChecked(), _on_saved),
            daemon=True,
        ).start()

    def set_busy_controls(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)
        self.btn_preview.setEnabled(not busy)
