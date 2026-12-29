"""Вкладка 1: Монтаж серии / матча (Qt6)."""
import os
import threading

from PySide6 import QtCore, QtWidgets

from studio.config import (
    MontageSnapshot,
    format_time_hms,
    parse_time_list,
    parse_time_str,
)
from studio.detectors import detect_dota_maps
from studio.ffmpeg_ops import CancelledError
from studio.pipelines import prepare_intro_clip, run_montage_pipeline
from .widgets import (
    CoordsRow,
    FilePickerRow,
    SectionCard,
    ToggleSwitch,
    make_scrollable_page,
    make_time_edit,
)


class MontageTab(QtWidgets.QWidget):
    """Основная вкладка монтажа VOD серии Dota 2."""

    def __init__(self, app_win, parent=None):
        super().__init__(parent)
        self.app = app_win
        self.cut_blur_zones: list[list[int]] = []

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, lay = make_scrollable_page(
            "Монтаж VOD",
            "Нарезка серии или отдельной катки: килы CV v3, хайп чата, речь Silero VAD, цензура, размытия, реклама и полные катки для Telegram.",
        )
        outer.addWidget(page)

        # 1. Файлы
        c_files = SectionCard("Исходные файлы", "Перетащите файлы из Проводника прямо в нужные поля.")
        self.cut_input = FilePickerRow(
            "Исходный VOD:", "open", "Видео (*.mp4 *.mkv *.avi *.ts *.flv);;Все файлы (*.*)"
        )
        self.cut_input.pathChanged.connect(self._on_input_picked)
        c_files.add_widget(self.cut_input)

        self.cut_chat_vid = FilePickerRow(
            "Видео чата (опц.):", "open", "Видео чата (*.mov *.webm *.mp4 *.mkv);;Все файлы (*.*)"
        )
        self.cut_chat_vid.pathChanged.connect(lambda _: self.app.save_settings())
        c_files.add_widget(self.cut_chat_vid)

        self.cut_chat_json = FilePickerRow(
            "JSON чата (хайп):", "open", "JSON чата (*.json);;Все файлы (*.*)"
        )
        self.cut_chat_json.pathChanged.connect(lambda _: self.app.save_settings())
        c_files.add_widget(self.cut_chat_json)

        self.cut_output = FilePickerRow(
            "Сохранить как:", "save", "MP4 видео (*.mp4)"
        )
        self.cut_output.pathChanged.connect(lambda _: self.app.save_settings())
        c_files.add_widget(self.cut_output)

        self.swears_file = FilePickerRow(
            "Словарь матов (.txt):", "open", "Текстовый словарь (*.txt);;Все файлы (*.*)"
        )
        self.swears_file.pathChanged.connect(self._on_swears_picked)
        c_files.add_widget(self.swears_file)
        lay.addWidget(c_files)

        # 2. Границы карт и драфты
        c_maps = SectionCard(
            "Карты и таймкоды",
            "В каждую карту гарантированно попадают драфт (указано ниже) и падение трона (120 с).",
        )
        self.btn_detect_maps = QtWidgets.QPushButton("Найти карты автоматически")
        self.btn_detect_maps.clicked.connect(self.auto_detect_maps)
        c_maps.add_header_widget(self.btn_detect_maps)

        mode_row = QtWidgets.QHBoxLayout()
        self.rb_series = QtWidgets.QRadioButton("Серия карт (2–5 карт)")
        self.rb_single = QtWidgets.QRadioButton("Одиночный матч (1 игра)")
        self.rb_series.setChecked(True)
        self.rb_series.toggled.connect(self._toggle_map_mode)
        mode_row.addWidget(self.rb_series)
        mode_row.addSpacing(14)
        mode_row.addWidget(self.rb_single)
        mode_row.addStretch(1)
        c_maps.add_layout(mode_row)

        # Одиночная карта
        self.single_widget = QtWidgets.QWidget()
        s_lay = QtWidgets.QHBoxLayout(self.single_widget)
        s_lay.setContentsMargins(0, 2, 0, 0)
        s_lay.setSpacing(8)
        s_lay.addWidget(QtWidgets.QLabel("Начало драфта:"))
        self.start_time = make_time_edit("00:00:00", 96)
        s_lay.addWidget(self.start_time)
        s_lay.addSpacing(14)
        s_lay.addWidget(QtWidgets.QLabel("Падение трона:"))
        self.end_time = make_time_edit("", 96, "до конца")
        s_lay.addWidget(self.end_time)
        s_lay.addStretch(1)
        c_maps.add_widget(self.single_widget)

        # Серия карт (табличная сетка 5 карт + длительность драфта)
        self.series_widget = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self.series_widget)
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        defaults_maps = [
            ("00:25:00", "01:15:00"),
            ("01:40:00", "02:35:00"),
            ("03:00:00", "03:55:00"),
            ("04:20:00", "05:15:00"),
            ("05:40:00", "06:35:00"),
        ]
        self.map_edits: list[tuple[QtWidgets.QLineEdit, QtWidgets.QLineEdit]] = []
        self.draft_spins: list[QtWidgets.QDoubleSpinBox] = []

        for idx, (ds, de) in enumerate(defaults_maps):
            row_i = idx // 2
            col_off = (idx % 2) * 5
            lbl = QtWidgets.QLabel(f"Карта {idx + 1}")
            lbl.setObjectName("FieldLabel")
            lbl.setFixedWidth(56)
            es = make_time_edit(ds, 96)
            dash = QtWidgets.QLabel("—")
            ee = make_time_edit(de, 96)
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(0.5, 30.0)
            sp.setSingleStep(0.5)
            sp.setDecimals(1)
            sp.setValue(1.5)
            sp.setSuffix(" мин")
            sp.setToolTip(f"Сколько минут драфта оставить для карты {idx + 1}")
            sp.setFixedWidth(84)

            grid.addWidget(lbl, row_i, col_off)
            grid.addWidget(es, row_i, col_off + 1)
            grid.addWidget(dash, row_i, col_off + 2)
            grid.addWidget(ee, row_i, col_off + 3)
            grid.addWidget(sp, row_i, col_off + 4)
            self.map_edits.append((es, ee))
            self.draft_spins.append(sp)
        grid.setColumnStretch(10, 1)
        c_maps.add_widget(self.series_widget)
        self._toggle_map_mode()
        lay.addWidget(c_maps)

        # 3. Хронометраж, режимы и хук
        c_story = SectionCard("Хронометраж и режимы отбора")
        dur_row = QtWidgets.QHBoxLayout()
        self.target_lbl = QtWidgets.QLabel("Длина ролика: 120 мин (2ч 00м)")
        self.target_lbl.setStyleSheet("font-weight: 600; font-size: 13.5px;")
        dur_row.addWidget(self.target_lbl)
        dur_row.addStretch(1)

        self._preset_btns = {}
        for mins in (30, 60, 90, 120, 150):
            txt = f"{mins} м" if mins < 60 else (f"{mins // 60}ч" if mins % 60 == 0 else f"{mins}м")
            b = QtWidgets.QPushButton(txt)
            b.setProperty("chip", True)
            b.clicked.connect(lambda _=False, v=mins: self.cut_slider.setValue(v))
            dur_row.addWidget(b)
            self._preset_btns[mins] = b
        c_story.add_layout(dur_row)

        self.cut_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.cut_slider.setRange(20, 180)
        self.cut_slider.setValue(120)
        self.cut_slider.valueChanged.connect(self._on_dur_changed)
        c_story.add_widget(self.cut_slider)
        self._on_dur_changed(120)

        # Сетка переключателей (аккуратно в 2 колонки)
        opts_grid = QtWidgets.QGridLayout()
        opts_grid.setHorizontalSpacing(22)
        opts_grid.setVerticalSpacing(8)
        self.sw_teaser = ToggleSwitch("YouTube-хук (3 лучших момента в начале)", True)
        self.sw_intro = ToggleSwitch("Сохранять драфты (пики)", True)
        self.sw_outro = ToggleSwitch("Сохранять падение тронов", True)
        self.sw_kills = ToggleSwitch("Все килы и бои (CV-счёт v3)", True)
        self.sw_smooth = ToggleSwitch("Плавные склейки (Fade)", True)
        self.sw_censor = ToggleSwitch("Цензура матов (Whisper)", True)
        self.sw_legacy = ToggleSwitch("Старый режим (максимум килов без жёсткого лимита)", True)
        self.sw_smart = ToggleSwitch("Умный добор моментов (DeepSeek)", False)

        toggles = [
            self.sw_teaser, self.sw_kills,
            self.sw_intro, self.sw_smooth,
            self.sw_outro, self.sw_censor,
            self.sw_legacy, self.sw_smart,
        ]
        for i, w in enumerate(toggles):
            opts_grid.addWidget(w, i // 2, i % 2)
        c_story.add_layout(opts_grid)

        # Сдвиг звука + хук из вебки
        sync_row = QtWidgets.QHBoxLayout()
        sync_row.addWidget(QtWidgets.QLabel("Сдвиг звука (мс):"))
        self.audio_delay = QtWidgets.QSpinBox()
        self.audio_delay.setRange(-1000, 1000)
        self.audio_delay.setSingleStep(50)
        self.audio_delay.setValue(0)
        self.audio_delay.setFixedWidth(86)
        sync_row.addWidget(self.audio_delay)
        sync_row.addStretch(1)
        c_story.add_layout(sync_row)

        self.sw_teaser_cam = ToggleSwitch("Хук из вебки (крупный план вместо игры)", False)
        self.teaser_cam_coords = CoordsRow(
            "Указать вебку", defaults=(1520, 720, 400, 300), leading_widget=self.sw_teaser_cam
        )
        self.teaser_cam_coords.pickRequested.connect(self._pick_teaser_cam)
        c_story.add_widget(self.teaser_cam_coords)
        lay.addWidget(c_story)

        # 4. Слои на кадре: Чат, Баннер PNG, Зоны размытия
        c_layers = SectionCard(
            "Оформление кадра: чат, баннер и размытие",
            "Чат всегда накладывается поверх размытия, а размытие внутри вебки применяется до зума в начальном хуке.",
        )
        self.sw_use_chat = ToggleSwitch("Накладывать видео чата", True)
        self.chat_coords = CoordsRow(
            "Позиция чата", defaults=(35, 240, 340, 550), leading_widget=self.sw_use_chat
        )
        self.chat_coords.pickRequested.connect(self._pick_chat_box)
        c_layers.add_widget(self.chat_coords)

        div1 = QtWidgets.QFrame()
        div1.setFixedHeight(1)
        div1.setStyleSheet("background:#232837; border:none;")
        c_layers.add_widget(div1)

        self.sw_use_overlay = ToggleSwitch("Закрывать баннер картинкой PNG (×1.5)", True)
        self.banner_coords = CoordsRow(
            "Указать баннер", defaults=(1580, 30, 290, 70), leading_widget=self.sw_use_overlay
        )
        self.banner_coords.pickRequested.connect(self._pick_banner_box)
        c_layers.add_widget(self.banner_coords)

        self.overlay_file = FilePickerRow(
            "Картинка PNG:", "open", "PNG изображение (*.png);;Все файлы (*.*)"
        )
        self.overlay_file.pathChanged.connect(lambda _: self.app.save_settings())
        c_layers.add_widget(self.overlay_file)

        div2 = QtWidgets.QFrame()
        div2.setFixedHeight(1)
        div2.setStyleSheet("background:#232837; border:none;")
        c_layers.add_widget(div2)

        bl_row = QtWidgets.QHBoxLayout()
        self.sw_use_blur = ToggleSwitch("Размытие областей", False)
        bl_row.addWidget(self.sw_use_blur)
        bl_row.addSpacing(8)
        btn_add_blur = QtWidgets.QPushButton("+ Добавить область")
        btn_add_blur.clicked.connect(self.add_blur_zone)
        bl_row.addWidget(btn_add_blur)
        btn_del_blur = QtWidgets.QPushButton("Удалить выбранное")
        btn_del_blur.clicked.connect(self.remove_blur_zone)
        bl_row.addWidget(btn_del_blur)
        btn_clr_blur = QtWidgets.QPushButton("Очистить")
        btn_clr_blur.setProperty("variant", "ghost")
        btn_clr_blur.clicked.connect(self.clear_blur_zones)
        bl_row.addWidget(btn_clr_blur)
        bl_row.addStretch(1)
        c_layers.add_layout(bl_row)

        self.blur_list = QtWidgets.QListWidget()
        self.blur_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.blur_list.setFixedHeight(78)
        c_layers.add_widget(self.blur_list)
        lay.addWidget(c_layers)

        # 5. Интро, реклама и полные катки для Telegram
        c_extra = SectionCard("Интро, реклама и полные катки для Telegram")

        intro_top = QtWidgets.QHBoxLayout()
        self.sw_custom_intro = ToggleSwitch("Вставлять своё интро после хука", False)
        intro_top.addWidget(self.sw_custom_intro)
        intro_top.addStretch(1)
        self.btn_preview_intro = QtWidgets.QPushButton("Превью интро")
        self.btn_preview_intro.clicked.connect(self.preview_custom_intro)
        intro_top.addWidget(self.btn_preview_intro)
        c_extra.add_layout(intro_top)

        self.custom_intro_file = FilePickerRow(
            "Файл интро:", "open", "Видео (*.mp4 *.mov *.mkv *.webm);;Все файлы (*.*)"
        )
        self.custom_intro_file.pathChanged.connect(self._on_intro_picked)
        c_extra.add_widget(self.custom_intro_file)

        div3 = QtWidgets.QFrame()
        div3.setFixedHeight(1)
        div3.setStyleSheet("background:#232837; border:none;")
        c_extra.add_widget(div3)

        ad_top = QtWidgets.QHBoxLayout()
        self.sw_ad_cut = ToggleSwitch("Вставлять рекламу в паузе речи (±30 с)", False)
        ad_top.addWidget(self.sw_ad_cut)
        ad_top.addSpacing(12)
        ad_top.addWidget(QtWidgets.QLabel("Тайминги:"))
        self.ad_cut_time = make_time_edit("01:00", 160, "01:00, 25:00")
        ad_top.addWidget(self.ad_cut_time)
        ad_top.addStretch(1)
        c_extra.add_layout(ad_top)

        self.ad_cut_file = FilePickerRow(
            "Рекламный ролик:", "open", "Видео (*.mp4 *.mov *.mkv);;Все файлы (*.*)"
        )
        self.ad_cut_file.pathChanged.connect(self._on_ad_picked)
        c_extra.add_widget(self.ad_cut_file)

        div4 = QtWidgets.QFrame()
        div4.setFixedHeight(1)
        div4.setStyleSheet("background:#232837; border:none;")
        c_extra.add_widget(div4)

        tg_row = QtWidgets.QHBoxLayout()
        self.sw_tg_full = ToggleSwitch("Сохранять полные катки для Telegram (без цензуры и рекламы, -c copy)", False)
        tg_row.addWidget(self.sw_tg_full)
        tg_row.addStretch(1)
        tg_row.addWidget(QtWidgets.QLabel("Лимит части:"))
        self.tg_limit = QtWidgets.QComboBox()
        self.tg_limit.addItems(["2 ГБ", "4 ГБ (Premium)", "Не резать"])
        self.tg_limit.setFixedWidth(145)
        tg_row.addWidget(self.tg_limit)
        c_extra.add_layout(tg_row)
        lay.addWidget(c_extra)

        # Кнопки запуска
        act_row = QtWidgets.QHBoxLayout()
        act_row.setSpacing(10)
        self.btn_run = QtWidgets.QPushButton("Собрать финал")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.start_cutter)
        act_row.addWidget(self.btn_run, 1)

        self.btn_plan = QtWidgets.QPushButton("Проверить план (без рендера)")
        self.btn_plan.setMinimumHeight(40)
        self.btn_plan.clicked.connect(self.start_plan)
        act_row.addWidget(self.btn_plan)
        lay.addLayout(act_row)
        lay.addStretch(1)

    def _on_input_picked(self, fn: str) -> None:
        if not fn:
            return
        d, b = os.path.split(fn)
        name, _ = os.path.splitext(b)
        self.cut_output.setText(os.path.normpath(os.path.join(d, f"{name}_FINAL_SERIES.mp4")))
        self.app.save_settings()

    def _on_swears_picked(self, fn: str) -> None:
        if fn:
            self.app.sync_swears_paths(fn)
            self.app.save_settings()

    def _on_intro_picked(self, fn: str) -> None:
        if fn:
            self.sw_custom_intro.setChecked(True)
            self.app.save_settings()

    def _on_ad_picked(self, fn: str) -> None:
        if fn:
            self.sw_ad_cut.setChecked(True)
            self.app.save_settings()

    def _toggle_map_mode(self) -> None:
        is_series = self.rb_series.isChecked()
        self.series_widget.setVisible(is_series)
        self.single_widget.setVisible(not is_series)

    def _on_dur_changed(self, val: int) -> None:
        h, m = divmod(int(val), 60)
        self.target_lbl.setText(f"Целевая длина ролика: {val} мин ({h}ч {m:02d}м)")
        for mins, btn in self._preset_btns.items():
            btn.setProperty("selected", mins == val)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _all_overlays(self):
        ov = []
        if self.sw_use_chat.isChecked():
            cx, cy, cw, ch = self.chat_coords.box()
            if cw > 10 and ch > 10:
                ov.append((cx, cy, cw, ch, "#06B6D4", "ЧАТ"))
        if self.sw_use_overlay.isChecked():
            bx, by, bw, bh = self.banner_coords.box()
            if bw > 10 and bh > 10:
                ov.append((bx, by, bw, bh, "#F59E0B", "БАННЕР"))
        for idx, (zx, zy, zw, zh) in enumerate(self.cut_blur_zones, 1):
            ov.append((zx, zy, zw, zh, "#A855F7", f"BLUR #{idx}"))
        return ov

    def _pick_chat_box(self) -> None:
        res = self.app.open_roi_picker(
            self.cut_input.text(), "Позиция чата на кадре",
            overlays=self._all_overlays(), initial_box=self.chat_coords.box(),
        )
        if res:
            self.chat_coords.set_box(*res[0])
            self.sw_use_chat.setChecked(True)
            self.app.save_settings()
            self.app.log(f"[ЧАТ] Позиция задана: X={res[0][0]}, Y={res[0][1]}, {res[0][2]}×{res[0][3]}")

    def _pick_banner_box(self) -> None:
        res = self.app.open_roi_picker(
            self.cut_input.text(), "Позиция баннера для закрытия PNG",
            overlays=self._all_overlays(), initial_box=self.banner_coords.box(),
        )
        if res:
            self.banner_coords.set_box(*res[0])
            self.sw_use_overlay.setChecked(True)
            self.app.save_settings()
            self.app.log(f"[БАННЕР] Позиция задана: X={res[0][0]}, Y={res[0][1]}, {res[0][2]}×{res[0][3]}")

    def _pick_teaser_cam(self) -> None:
        res = self.app.open_roi_picker(
            self.cut_input.text(), "Область вебки для начального хука",
            overlays=self._all_overlays(), initial_box=self.teaser_cam_coords.box(),
        )
        if res:
            self.teaser_cam_coords.set_box(*res[0])
            self.sw_teaser_cam.setChecked(True)
            self.app.save_settings()
            self.app.log(f"[ХУК] Вебка задана: X={res[0][0]}, Y={res[0][1]}, {res[0][2]}×{res[0][3]}")

    def refresh_blur_list(self) -> None:
        self.blur_list.clear()
        if not self.cut_blur_zones:
            it = QtWidgets.QListWidgetItem("Области размытия не заданы — нажмите «+ Добавить область»")
            it.setFlags(QtCore.Qt.NoItemFlags)
            self.blur_list.addItem(it)
            return
        for idx, (zx, zy, zw, zh) in enumerate(self.cut_blur_zones, 1):
            self.blur_list.addItem(f"#{idx}   X={zx}, Y={zy}, {zw}×{zh} px")

    def add_blur_zone(self) -> None:
        res = self.app.open_roi_picker(
            self.cut_input.text(), f"Новая область размытия #{len(self.cut_blur_zones) + 1}",
            overlays=self._all_overlays(),
        )
        if res:
            bx, by, bw, bh = res[0]
            self.cut_blur_zones.append([bx, by, bw, bh])
            self.sw_use_blur.setChecked(True)
            self.refresh_blur_list()
            self.app.save_settings()
            self.app.log(f"[РАЗМЫТИЕ] Добавлена область #{len(self.cut_blur_zones)}: X={bx}, Y={by}, {bw}×{bh}")

    def remove_blur_zone(self) -> None:
        rows = sorted((idx.row() for idx in self.blur_list.selectedIndexes()), reverse=True)
        if not rows or not self.cut_blur_zones:
            return
        for r in rows:
            if 0 <= r < len(self.cut_blur_zones):
                self.cut_blur_zones.pop(r)
        if not self.cut_blur_zones:
            self.sw_use_blur.setChecked(False)
        self.refresh_blur_list()
        self.app.save_settings()

    def clear_blur_zones(self) -> None:
        self.cut_blur_zones.clear()
        self.sw_use_blur.setChecked(False)
        self.refresh_blur_list()
        self.app.save_settings()

    def get_parsed_maps(self):
        maps = []
        if not self.rb_series.isChecked():
            st = parse_time_str(self.start_time.text()) or 0.0
            en = parse_time_str(self.end_time.text())
            maps.append((1, st, en))
        else:
            for idx, (es, ee) in enumerate(self.map_edits, 1):
                s_str, e_str = es.text().strip(), ee.text().strip()
                if s_str and e_str:
                    st = parse_time_str(s_str)
                    en = parse_time_str(e_str)
                    if st is not None and en is not None and en > st:
                        maps.append((idx, st, en))
        return maps

    def build_snapshot(self) -> MontageSnapshot:
        ad_req = tuple(parse_time_list(self.ad_cut_time.text()) or [])
        blur_zones = tuple(tuple(int(v) for v in z) for z in self.cut_blur_zones) if self.sw_use_blur.isChecked() else ()
        return MontageSnapshot(
            target_mins=int(self.cut_slider.value()),
            legacy_mode=bool(self.sw_legacy.isChecked()),
            use_chat=bool(self.sw_use_chat.isChecked()),
            do_teaser=bool(self.sw_teaser.isChecked()),
            do_censor=bool(self.sw_censor.isChecked()),
            use_overlay=bool(self.sw_use_overlay.isChecked()),
            do_keep_kills=bool(self.sw_kills.isChecked()),
            do_smooth=bool(self.sw_smooth.isChecked()),
            keep_intro=bool(self.sw_intro.isChecked()),
            keep_outro=bool(self.sw_outro.isChecked()),
            smart_fill=bool(self.sw_smart.isChecked()),
            smart_key=self.app.get_deepseek_key(),
            chat_json_path=self.cut_chat_json.text(),
            maps=tuple(self.get_parsed_maps()),
            draft_mins=tuple(float(sp.value()) for sp in self.draft_spins),
            blur_zones=blur_zones,
            do_tg_full=bool(self.sw_tg_full.isChecked()),
            tg_full_limit=self.tg_limit.currentText(),
            teaser_cam_on=bool(self.sw_teaser_cam.isChecked()),
            teaser_cam_box=self.teaser_cam_coords.box(),
            custom_intro_on=bool(self.sw_custom_intro.isChecked()),
            custom_intro_file=self.custom_intro_file.text(),
            ad_cut_on=bool(self.sw_ad_cut.isChecked()),
            ad_cut_file=self.ad_cut_file.text(),
            ad_cut_times=ad_req,
            chat_box=self.chat_coords.box(),
            banner_box=self.banner_coords.box(),
            audio_delay_ms=int(self.audio_delay.value()),
        )

    def preview_custom_intro(self) -> None:
        src = self.custom_intro_file.text()
        if not src or not os.path.exists(src):
            self.app.show_error("Ошибка", "Сначала выберите файл интро.")
            return
        out = os.path.join(self.app.root_dir, "intro_preview.mp4")
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)

        def _work():
            try:
                prepare_intro_clip(ctx, src, self.cut_input.text(), out)
                ctx.log(f"[ИНТРО] Превью собрано: {out}")
                os.startfile(out)
            except Exception as e:
                ctx.on_error("Ошибка превью интро", str(e))
            finally:
                ctx.on_done()

        threading.Thread(target=_work, daemon=True).start()

    def auto_detect_maps(self) -> None:
        inp = self.cut_input.text()
        if not inp or not os.path.exists(inp):
            self.app.show_error("Ошибка", "Сначала выберите исходный VOD.")
            return
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)

        def _work():
            try:
                ctx.progress(10.0, "Автопоиск карт Dota 2...")
                ctx.log(f"[АВТОКАРТЫ] Сканирую VOD (1 кадр / 15 с): {os.path.basename(inp)}...")
                found = detect_dota_maps(inp, ctx.ffmpeg_bin, ctx.log)
                if not found:
                    ctx.log("[АВТОКАРТЫ] Игровой HUD Dota 2 не найден — задайте границы вручную.")
                    return

                def _apply():
                    if len(found) == 1:
                        self.rb_single.setChecked(True)
                        self.start_time.setText(format_time_hms(found[0][0]))
                        self.end_time.setText(format_time_hms(found[0][1]))
                    else:
                        self.rb_series.setChecked(True)
                        for idx, (es, ee) in enumerate(self.map_edits):
                            if idx < len(found):
                                es.setText(format_time_hms(found[idx][0]))
                                ee.setText(format_time_hms(found[idx][1]))
                            else:
                                es.clear()
                                ee.clear()
                    self.app.save_settings()
                    summary = "\n".join(
                        f"Карта {i + 1}: {format_time_hms(s)} — {format_time_hms(e)} ({int((e - s) // 60)} мин)"
                        for i, (s, e) in enumerate(found)
                    )
                    self.app.log("[АВТОКАРТЫ] Заполнены границы:\n" + summary)
                    self.app.show_info("Карты найдены", f"Найдено карт: {len(found)}\n\n{summary}")

                self.app.run_on_ui(_apply)
            except CancelledError:
                ctx.log("[АВТОКАРТЫ] Поиск остановлен пользователем.")
            except Exception as e:
                ctx.log(f"[АВТОКАРТЫ] Ошибка: {e}")
            finally:
                ctx.on_done()

        threading.Thread(target=_work, daemon=True).start()

    def start_plan(self) -> None:
        self.app.save_settings()
        inp = self.cut_input.text()
        if not inp or not os.path.exists(inp):
            self.app.show_error("Ошибка", "Исходный VOD не найден.")
            return
        snap = self.build_snapshot()
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(
            target=run_montage_pipeline,
            args=(ctx, inp, "", "", "", "", snap, True),
            daemon=True,
        ).start()

    def start_cutter(self) -> None:
        self.app.save_settings()
        inp = self.cut_input.text()
        chat_vid = self.cut_chat_vid.text()
        out = self.cut_output.text()
        sw_file = self.swears_file.text()
        png_file = self.overlay_file.text()

        if not inp or not os.path.exists(inp):
            self.app.show_error("Ошибка", "Исходный VOD не найден."); return
        if not out:
            self.app.show_error("Ошибка", "Укажите путь сохранения."); return
        if self.sw_use_overlay.isChecked() and (not png_file or not os.path.exists(png_file)):
            self.app.show_error("Ошибка", "PNG файл баннера не найден."); return
        if self.sw_censor.isChecked() and (not sw_file or not os.path.exists(sw_file)):
            self.app.show_error("Ошибка", "Файл словаря матов не найден."); return
        if self.sw_custom_intro.isChecked():
            ci = self.custom_intro_file.text()
            if not ci or not os.path.exists(ci):
                self.app.show_error("Ошибка", "Выберите файл интро."); return
        if self.sw_ad_cut.isChecked():
            adf = self.ad_cut_file.text()
            if not adf or not os.path.exists(adf):
                self.app.show_error("Ошибка", "Выберите рекламный ролик."); return
            if not parse_time_list(self.ad_cut_time.text()):
                self.app.show_error("Ошибка", "Укажите тайминг рекламы в формате 01:00 или 01:00, 25:00."); return

        out_dir = os.path.dirname(os.path.abspath(out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        snap = self.build_snapshot()
        ctx = self.app.make_pipeline_ctx()
        self.app.set_busy(True)
        threading.Thread(
            target=run_montage_pipeline,
            args=(ctx, inp, chat_vid, out, sw_file, png_file, snap, False),
            daemon=True,
        ).start()

    def set_busy_controls(self, busy: bool) -> None:
        for b in (self.btn_run, self.btn_plan, self.btn_detect_maps, self.btn_preview_intro):
            b.setEnabled(not busy)
