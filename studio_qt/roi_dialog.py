"""Интерактивный Qt6-редактор областей (ROI) поверх кадра видео с плавной перемоткой."""
import os
from typing import Callable, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from studio.config import format_time_hms
from studio.ffmpeg_ops import extract_frame_pil_fast, media_duration
from .theme import COLORS, enable_windows_dark_titlebar


def _pil_to_qpixmap(pil_img) -> QtGui.QPixmap:
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    data = rgb.tobytes("raw", "RGB")
    qimg = QtGui.QImage(data, w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
    return QtGui.QPixmap.fromImage(qimg)


class _FrameWorker(QtCore.QThread):
    frameReady = QtCore.Signal(int, object)  # request_id, QImage/PIL

    def __init__(self, ffmpeg_bin: str, video_path: str, t_sec: float, req_id: int, parent=None):
        super().__init__(parent)
        self._ff = ffmpeg_bin
        self._vp = video_path
        self._t = t_sec
        self._req = req_id

    def run(self) -> None:
        img = extract_frame_pil_fast(self._ff, self._vp, self._t)
        self.frameReady.emit(self._req, img)


class _RoiGraphicsView(QtWidgets.QGraphicsView):
    """Canvas с аппаратным масштабированием, рисованием и перетаскиванием рамки."""
    selectionChanged = QtCore.Signal(int, int, int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(
            QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform
        )
        self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor("#090B0F")))
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setDragMode(QtWidgets.QGraphicsView.NoDrag)
        self.setCursor(QtCore.Qt.CrossCursor)

        self._pixmap_item = QtWidgets.QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self._overlay_items = []
        self._sel_rect_item = QtWidgets.QGraphicsRectItem()
        pen = QtGui.QPen(QtGui.QColor("#3B82F6"), 2.5)
        pen.setCosmetic(True)
        self._sel_rect_item.setPen(pen)
        self._sel_rect_item.setBrush(QtGui.QBrush(QtGui.QColor(59, 130, 246, 48)))
        self._sel_rect_item.setZValue(20)
        self._sel_rect_item.hide()
        self._scene.addItem(self._sel_rect_item)

        self._frame_w = 1920
        self._frame_h = 1080
        self._dragging = False
        self._start_pt = QtCore.QPointF()
        self._current_box: Optional[tuple[int, int, int, int]] = None

    def set_frame(self, pixmap: QtGui.QPixmap) -> None:
        first = self._pixmap_item.pixmap().isNull()
        self._frame_w = pixmap.width()
        self._frame_h = pixmap.height()
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(0, 0, self._frame_w, self._frame_h)
        if first:
            self.fitInView(self._scene.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def set_overlays(self, overlays) -> None:
        for it in self._overlay_items:
            self._scene.removeItem(it)
        self._overlay_items.clear()
        for (ox, oy, ow, oh, color, label) in (overlays or []):
            rect_it = QtWidgets.QGraphicsRectItem(ox, oy, ow, oh)
            pen = QtGui.QPen(QtGui.QColor(color), 2.0, QtCore.Qt.DashLine)
            pen.setCosmetic(True)
            rect_it.setPen(pen)
            col = QtGui.QColor(color)
            col.setAlpha(30)
            rect_it.setBrush(QtGui.QBrush(col))
            rect_it.setZValue(10)
            self._scene.addItem(rect_it)
            self._overlay_items.append(rect_it)
            if label:
                txt = QtWidgets.QGraphicsSimpleTextItem(label)
                txt.setBrush(QtGui.QBrush(QtGui.QColor(color)))
                fnt = QtGui.QFont("Segoe UI", 12, QtGui.QFont.Bold)
                txt.setFont(fnt)
                txt.setPos(ox + 6, max(2, oy - 24))
                txt.setZValue(11)
                self._scene.addItem(txt)
                self._overlay_items.append(txt)

    def set_initial_box(self, box: Optional[tuple[int, int, int, int]]) -> None:
        if not box:
            return
        x, y, w, h = box
        if w > 8 and h > 8:
            self._current_box = (int(x), int(y), int(w), int(h))
            self._sel_rect_item.setRect(x, y, w, h)
            self._sel_rect_item.show()
            self.selectionChanged.emit(*self._current_box)

    def current_box(self) -> Optional[tuple[int, int, int, int]]:
        return self._current_box

    def frame_size(self) -> tuple[int, int]:
        return self._frame_w, self._frame_h

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._pixmap_item.pixmap().isNull():
            self.fitInView(self._scene.sceneRect(), QtCore.Qt.KeepAspectRatio)

    def _clamp(self, pt: QtCore.QPointF) -> QtCore.QPointF:
        return QtCore.QPointF(
            max(0.0, min(float(self._frame_w), pt.x())),
            max(0.0, min(float(self._frame_h), pt.y())),
        )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self._dragging = True
            self._start_pt = self._clamp(self.mapToScene(event.position().toPoint()))
            self._sel_rect_item.setRect(QtCore.QRectF(self._start_pt, self._start_pt))
            self._sel_rect_item.show()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging:
            cur = self._clamp(self.mapToScene(event.position().toPoint()))
            r = QtCore.QRectF(self._start_pt, cur).normalized()
            self._sel_rect_item.setRect(r)
            box = (int(round(r.x())), int(round(r.y())), int(round(r.width())), int(round(r.height())))
            self._current_box = box
            self.selectionChanged.emit(*box)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton and self._dragging:
            self._dragging = False
            cur = self._clamp(self.mapToScene(event.position().toPoint()))
            r = QtCore.QRectF(self._start_pt, cur).normalized()
            box = (int(round(r.x())), int(round(r.y())), int(round(r.width())), int(round(r.height())))
            if box[2] >= 8 and box[3] >= 8:
                self._current_box = box
                self.selectionChanged.emit(*box)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class RoiSelectorDialog(QtWidgets.QDialog):
    """Модальное окно выбора области на видео с асинхронной перемоткой таймлайна."""

    def __init__(
        self,
        ffmpeg_bin: str,
        video_path: str,
        title: str = "Выбор области на кадре",
        overlays=None,
        initial_box: Optional[tuple[int, int, int, int]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1120, 740)
        self.setMinimumSize(760, 520)

        self._ff = ffmpeg_bin
        self._vp = video_path
        self._overlays = overlays or []
        self._dur = media_duration(video_path, ffmpeg_bin) or 60.0
        self._req_id = 0
        self._worker: Optional[_FrameWorker] = None
        self.selected_box: Optional[tuple[int, int, int, int]] = None
        self.frame_size: tuple[int, int] = (1920, 1080)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        # Верхняя строка: инструкция + живые координаты
        top = QtWidgets.QHBoxLayout()
        hint = QtWidgets.QLabel("Зажмите ЛКМ и выделите нужную область. Перемотайте кадр ниже, если нужен игровой момент.")
        hint.setObjectName("HintLabel")
        top.addWidget(hint, 1)

        self._coords_badge = QtWidgets.QLabel("Область не выбрана")
        self._coords_badge.setStyleSheet(
            "background:#182032; color:#93C5FD; border:1px solid #2A3C63; "
            "border-radius:6px; padding:4px 10px; font-family:Consolas; font-size:12px;"
        )
        top.addWidget(self._coords_badge)
        lay.addLayout(top)

        # Canvas
        self._view = _RoiGraphicsView(self)
        self._view.selectionChanged.connect(self._on_sel_changed)
        lay.addWidget(self._view, 1)

        # Таймлайн
        tl = QtWidgets.QHBoxLayout()
        tl.setSpacing(6)
        self._time_lbl = QtWidgets.QLabel(f"00:00 / {format_time_hms(self._dur)}")
        self._time_lbl.setProperty("mono", True)
        self._time_lbl.setFixedWidth(135)
        tl.addWidget(self._time_lbl)

        for label, delta in (("-30с", -30), ("-5с", -5)):
            b = QtWidgets.QPushButton(label)
            b.setFixedWidth(48)
            b.clicked.connect(lambda _=False, d=delta: self._step_time(d))
            tl.addWidget(b)

        self._slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._slider.setRange(0, max(1, int(self._dur)))
        init_t = int(min(max(10.0, self._dur * 0.25), max(0.0, self._dur - 1.0)))
        self._slider.setValue(init_t)
        self._slider.valueChanged.connect(self._on_slider_moved)
        tl.addWidget(self._slider, 1)

        for label, delta in (("+5с", 5), ("+30с", 30)):
            b = QtWidgets.QPushButton(label)
            b.setFixedWidth(48)
            b.clicked.connect(lambda _=False, d=delta: self._step_time(d))
            tl.addWidget(b)
        lay.addLayout(tl)

        # Нижние кнопки
        btns = QtWidgets.QHBoxLayout()
        self._status_lbl = QtWidgets.QLabel("Загрузка кадра...")
        self._status_lbl.setObjectName("HintLabel")
        btns.addWidget(self._status_lbl, 1)

        btn_cancel = QtWidgets.QPushButton("Отмена")
        btn_cancel.clicked.connect(self.reject)
        btns.addWidget(btn_cancel)

        self._btn_ok = QtWidgets.QPushButton("Применить область")
        self._btn_ok.setProperty("variant", "primary")
        self._btn_ok.setEnabled(False)
        self._btn_ok.clicked.connect(self._accept)
        btns.addWidget(self._btn_ok)
        lay.addLayout(btns)

        self._debounce = QtCore.QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(120)
        self._debounce.timeout.connect(self._load_current_frame)

        self._initial_box = initial_box
        self._time_lbl.setText(f"{format_time_hms(init_t)} / {format_time_hms(self._dur)}")
        QtCore.QTimer.singleShot(0, self._load_current_frame)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        enable_windows_dark_titlebar(self)

    def _step_time(self, delta: int) -> None:
        self._slider.setValue(max(0, min(self._slider.maximum(), self._slider.value() + delta)))

    def _on_slider_moved(self, val: int) -> None:
        self._time_lbl.setText(f"{format_time_hms(val)} / {format_time_hms(self._dur)}")
        self._debounce.start()

    def _load_current_frame(self) -> None:
        self._req_id += 1
        req = self._req_id
        t_sec = float(self._slider.value())
        self._status_lbl.setText(f"Декодирую кадр на {format_time_hms(t_sec)}...")
        w = _FrameWorker(self._ff, self._vp, t_sec, req, self)
        w.frameReady.connect(self._on_frame_ready)
        w.finished.connect(w.deleteLater)
        self._worker = w
        w.start()

    def _on_frame_ready(self, req_id: int, pil_img) -> None:
        if req_id != self._req_id:
            return
        if pil_img is None:
            self._status_lbl.setText("Не удалось прочитать кадр на этом тайминге.")
            return
        pix = _pil_to_qpixmap(pil_img)
        self._view.set_frame(pix)
        self.frame_size = self._view.frame_size()
        self._view.set_overlays(self._overlays)
        if self._initial_box:
            self._view.set_initial_box(self._initial_box)
            self._initial_box = None
        self._status_lbl.setText(f"Кадр {self.frame_size[0]}×{self.frame_size[1]} загружен")

    def _on_sel_changed(self, x: int, y: int, w: int, h: int) -> None:
        self._coords_badge.setText(f"X: {x}   Y: {y}   W: {w}   H: {h}")
        self._btn_ok.setEnabled(w >= 8 and h >= 8)

    def _accept(self) -> None:
        box = self._view.current_box()
        if not box or box[2] < 8 or box[3] < 8:
            return
        self.selected_box = box
        self.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key_Left:
            self._step_time(-5)
            return
        if event.key() == QtCore.Qt.Key_Right:
            self._step_time(5)
            return
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and self._btn_ok.isEnabled():
            self._accept()
            return
        super().keyPressEvent(event)
