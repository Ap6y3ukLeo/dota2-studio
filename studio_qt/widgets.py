"""Переиспользуемые виджеты Qt6: Drag&Drop-поля файлов, карточки секций, переключатели, координаты, консоль."""
import os
from typing import Callable, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from .theme import COLORS


class ToggleSwitch(QtWidgets.QCheckBox):
    """Современный анимированный pill-переключатель в стиле Windows 11 / DaVinci."""

    def __init__(self, text: str = "", checked: bool = False, parent=None):
        super().__init__(text, parent)
        self._offset = 1.0 if checked else 0.0
        self._anim = QtCore.QPropertyAnimation(self, b"thumbOffset", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setChecked(checked)
        self.toggled.connect(self._on_toggled)

    @QtCore.Property(float)
    def thumbOffset(self) -> float:
        return self._offset

    @thumbOffset.setter
    def thumbOffset(self, val: float) -> None:
        self._offset = val
        self.update()

    def _on_toggled(self, state: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(1.0 if state else 0.0)
        self._anim.start()

    def sizeHint(self) -> QtCore.QSize:
        fm = self.fontMetrics()
        tw = fm.horizontalAdvance(self.text()) if self.text() else 0
        w = 38 + (10 + tw if tw else 0)
        h = max(22, fm.height() + 4)
        return QtCore.QSize(w, h)

    def hitButton(self, pos: QtCore.QPoint) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)

        tw, th = 36, 20
        ty = (self.height() - th) / 2.0
        track_rect = QtCore.QRectF(0.5, ty, tw, th)

        if not self.isEnabled():
            bg = QtGui.QColor("#1E222D")
            thumb_col = QtGui.QColor("#525B70")
        else:
            off_c = QtGui.QColor("#2D3548")
            on_c = QtGui.QColor(COLORS["accent"])
            t = self._offset
            bg = QtGui.QColor(
                int(off_c.red() + (on_c.red() - off_c.red()) * t),
                int(off_c.green() + (on_c.green() - off_c.green()) * t),
                int(off_c.blue() + (on_c.blue() - off_c.blue()) * t),
            )
            thumb_col = QtGui.QColor("#FFFFFF")

        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(track_rect, th / 2.0, th / 2.0)

        r = 7.0
        cx = 3.0 + r + self._offset * (tw - 6.0 - 2.0 * r)
        cy = ty + th / 2.0
        p.setBrush(thumb_col)
        p.drawEllipse(QtCore.QPointF(cx, cy), r, r)

        if self.text():
            txt_col = QtGui.QColor(COLORS["text"] if self.isEnabled() else COLORS["text_muted"])
            p.setPen(txt_col)
            text_rect = QtCore.QRectF(tw + 10, 0, self.width() - tw - 10, self.height())
            p.drawText(text_rect, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, self.text())
        p.end()


class FileDropLineEdit(QtWidgets.QLineEdit):
    """Поле пути с поддержкой нативного Drag & Drop файлов из Проводника."""
    fileDropped = QtCore.Signal(str)

    def __init__(self, placeholder: str = "", accept_dirs: bool = False, parent=None):
        super().__init__(parent)
        self._accept_dirs = accept_dirs
        self.setAcceptDrops(True)
        if placeholder:
            self.setPlaceholderText(placeholder)

    def _set_drag_over(self, val: bool) -> None:
        self.setProperty("dragOver", val)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for u in event.mimeData().urls():
                if u.isLocalFile():
                    event.acceptProposedAction()
                    self._set_drag_over(True)
                    return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_drag_over(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        self._set_drag_over(False)
        urls = [u for u in event.mimeData().urls() if u.isLocalFile()]
        if not urls:
            return
        path = os.path.normpath(urls[0].toLocalFile())
        if self._accept_dirs and os.path.isfile(path):
            path = os.path.dirname(path)
        self.setText(path)
        self.fileDropped.emit(path)
        event.acceptProposedAction()


class FilePickerRow(QtWidgets.QWidget):
    """Строка выбора файла/папки: подпись + поле с Drag&Drop + кнопка Обзор."""
    pathChanged = QtCore.Signal(str)

    def __init__(
        self,
        label: str,
        mode: str = "open",
        file_filter: str = "Все файлы (*.*)",
        placeholder: str = "Перетащите файл сюда или нажмите «Обзор»...",
        button_text: str = "Обзор...",
        label_width: int = 165,
        dialog_title: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._mode = mode
        self._filter = file_filter
        self._title = dialog_title or label.rstrip(":")

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self.label = QtWidgets.QLabel(label)
        self.label.setObjectName("FieldLabel")
        self.label.setFixedWidth(label_width)
        lay.addWidget(self.label)

        self.edit = FileDropLineEdit(placeholder=placeholder, accept_dirs=(mode == "dir"))
        self.edit.fileDropped.connect(self.pathChanged.emit)
        lay.addWidget(self.edit, 1)

        self.btn = QtWidgets.QPushButton(button_text)
        self.btn.setFixedWidth(92)
        self.btn.clicked.connect(self._browse)
        lay.addWidget(self.btn)

    def _browse(self) -> None:
        cur = self.edit.text().strip()
        start_dir = os.path.dirname(cur) if cur and os.path.exists(os.path.dirname(cur)) else ""
        if self._mode == "dir":
            fn = QtWidgets.QFileDialog.getExistingDirectory(self, self._title, start_dir or cur)
        elif self._mode == "save":
            fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, self._title, cur or start_dir, self._filter)
        else:
            fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, self._title, start_dir, self._filter)
        if fn:
            norm = os.path.normpath(fn)
            self.edit.setText(norm)
            self.pathChanged.emit(norm)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, val: str) -> None:
        self.edit.setText(val or "")


class SectionCard(QtWidgets.QFrame):
    """Чистая плоская карточка секции с заголовком и опциональной правой панелью."""

    def __init__(self, title: str, subtitle: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("SectionCard")
        self._outer = QtWidgets.QVBoxLayout(self)
        self._outer.setContentsMargins(16, 13, 16, 14)
        self._outer.setSpacing(10)

        self.header_row = QtWidgets.QHBoxLayout()
        self.header_row.setContentsMargins(0, 0, 0, 0)
        self.header_row.setSpacing(8)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        self.title_lbl = QtWidgets.QLabel(title)
        self.title_lbl.setObjectName("SectionTitle")
        title_col.addWidget(self.title_lbl)
        if subtitle:
            sub = QtWidgets.QLabel(subtitle)
            sub.setObjectName("HintLabel")
            sub.setWordWrap(True)
            title_col.addWidget(sub)
        self.header_row.addLayout(title_col, 1)
        self._outer.addLayout(self.header_row)

        self.body = QtWidgets.QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(8)
        self._outer.addLayout(self.body)

    def add_header_widget(self, w: QtWidgets.QWidget) -> None:
        self.header_row.addWidget(w)

    def add_widget(self, w: QtWidgets.QWidget) -> None:
        self.body.addWidget(w)

    def add_layout(self, lay: QtWidgets.QLayout) -> None:
        self.body.addLayout(lay)


class CoordsRow(QtWidgets.QWidget):
    """Компактная строка координат X/Y/W/H + кнопка выбора области на кадре."""
    pickRequested = QtCore.Signal()

    def __init__(
        self,
        button_text: str = "Указать на кадре",
        defaults=(0, 0, 300, 100),
        leading_widget: Optional[QtWidgets.QWidget] = None,
        parent=None,
    ):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        if leading_widget is not None:
            lay.addWidget(leading_widget)

        self.btn_pick = QtWidgets.QPushButton(button_text)
        self.btn_pick.clicked.connect(self.pickRequested.emit)
        lay.addWidget(self.btn_pick)

        lay.addSpacing(4)
        self.spins = {}
        for key, val in zip(("x", "y", "w", "h"), defaults):
            lbl = QtWidgets.QLabel(f"{key.upper()}:")
            lbl.setObjectName("FieldLabel")
            lay.addWidget(lbl)
            sp = QtWidgets.QSpinBox()
            sp.setRange(0, 7680)
            sp.setValue(int(val))
            sp.setFixedWidth(74)
            lay.addWidget(sp)
            self.spins[key] = sp
        lay.addStretch(1)

    def box(self) -> tuple[int, int, int, int]:
        return (
            self.spins["x"].value(),
            self.spins["y"].value(),
            self.spins["w"].value(),
            self.spins["h"].value(),
        )

    def set_box(self, x: int, y: int, w: int, h: int) -> None:
        self.spins["x"].setValue(int(x))
        self.spins["y"].setValue(int(y))
        self.spins["w"].setValue(int(w))
        self.spins["h"].setValue(int(h))

    def set_box_str(self, x, y, w, h, fallback=(0, 0, 300, 100)) -> None:
        vals = []
        for raw, fb in zip((x, y, w, h), fallback):
            try:
                vals.append(int(str(raw).strip()))
            except Exception:
                vals.append(int(fb))
        self.set_box(*vals)


def make_time_edit(default: str = "", width: int = 86, placeholder: str = "00:00:00") -> QtWidgets.QLineEdit:
    ed = QtWidgets.QLineEdit(default)
    ed.setProperty("mono", True)
    ed.setPlaceholderText(placeholder)
    ed.setFixedWidth(width)
    ed.setAlignment(QtCore.Qt.AlignCenter)
    return ed


def make_scrollable_page(title: str, subtitle: str = "") -> tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
    """Создаёт плавно скроллируемую страницу вкладки с заголовком и максимальной шириной формы."""
    outer = QtWidgets.QWidget()
    outer_lay = QtWidgets.QVBoxLayout(outer)
    outer_lay.setContentsMargins(0, 0, 0, 0)
    outer_lay.setSpacing(0)

    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

    content = QtWidgets.QWidget()
    content.setObjectName("PageContent")
    lay = QtWidgets.QVBoxLayout(content)
    lay.setContentsMargins(24, 20, 24, 22)
    lay.setSpacing(12)

    hdr = QtWidgets.QVBoxLayout()
    hdr.setSpacing(3)
    t_lbl = QtWidgets.QLabel(title)
    t_lbl.setObjectName("PageTitle")
    hdr.addWidget(t_lbl)
    if subtitle:
        s_lbl = QtWidgets.QLabel(subtitle)
        s_lbl.setObjectName("PageSubtitle")
        s_lbl.setWordWrap(True)
        hdr.addWidget(s_lbl)
    lay.addLayout(hdr)

    scroll.setWidget(content)
    outer_lay.addWidget(scroll)
    return outer, lay


class LogConsole(QtWidgets.QPlainTextEdit):
    """Быстрая цветная консоль событий с ограничением буфера и автопрокруткой."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("LogConsole")
        self.setReadOnly(True)
        self.document().setMaximumBlockCount(4000)

    def append_line(self, text: str) -> None:
        color = "#D0D7E5"
        up = text.upper()
        if "[ОШИБКА]" in up or "ERROR" in up:
            color = "#F87171"
        elif "[ВНИМАНИЕ]" in up or "WARNING" in up:
            color = "#FBBF24"
        elif "[УСПЕХ]" in up or "ГОТОВО" in up:
            color = "#34D399"
        elif text.startswith("===") or text.startswith("---"):
            color = "#60A5FA"
        elif "[СИСТЕМА]" in up:
            color = "#94A3B8"

        sb = self.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4

        cursor = self.textCursor()
        cursor.movePosition(QtGui.QTextCursor.End)
        fmt = QtGui.QTextCharFormat()
        fmt.setForeground(QtGui.QColor(color))
        cursor.setCharFormat(fmt)
        if self.document().blockCount() > 1 or self.toPlainText():
            cursor.insertText("\n" + text)
        else:
            cursor.insertText(text)
        if at_bottom:
            sb.setValue(sb.maximum())
