"""Тёмная студийная тема (Graphite / Windows 11 Fluent) и нативный тёмный заголовок окна."""
import os
import sys

from PySide6 import QtCore, QtGui, QtWidgets

COLORS = {
    "bg": "#0E1015",
    "sidebar": "#13161E",
    "card": "#191D27",
    "card_border": "#252B3A",
    "input_bg": "#10131A",
    "input_border": "#2A3142",
    "input_focus": "#3B82F6",
    "text": "#EDF0F7",
    "text_sec": "#98A2B3",
    "text_muted": "#667085",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "accent_pressed": "#1D4ED8",
    "btn_bg": "#212635",
    "btn_hover": "#2A3144",
    "btn_border": "#30384D",
    "danger": "#DC2626",
    "danger_hover": "#B91C1C",
    "success": "#10B981",
    "warning": "#F59E0B",
    "divider": "#202533",
}


def enable_windows_dark_titlebar(widget: QtWidgets.QWidget) -> None:
    """Включает нативный тёмный заголовок окна Windows 10/11 (DWMWA_USE_IMMERSIVE_DARK_MODE)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        hwnd = int(widget.winId())
        val = ctypes.c_int(1)
        # 20 — Windows 10 20H1+ / Windows 11, 19 — ранние сборки Windows 10
        for attr in (20, 19):
            res = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)
            )
            if res == 0:
                break
    except Exception:
        pass


def build_stylesheet() -> str:
    c = COLORS
    return f"""
QWidget {{
    background-color: {c['bg']};
    color: {c['text']};
    font-family: "Segoe UI Variable", "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}

QMainWindow, QDialog {{
    background-color: {c['bg']};
}}

QWidget#PageContent {{
    background: transparent;
}}

QFrame#BottomDock QLabel, QFrame#Sidebar QLabel {{
    background: transparent;
}}

/* Сайдбар */
QFrame#Sidebar {{
    background-color: {c['sidebar']};
    border-right: 1px solid {c['divider']};
}}

QLabel#BrandTitle {{
    background: transparent;
    color: {c['text']};
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.2px;
}}

QLabel#BrandSub {{
    background: transparent;
    color: {c['text_muted']};
    font-size: 11px;
}}

QPushButton[navItem="true"] {{
    background-color: transparent;
    color: {c['text_sec']};
    border: none;
    border-left: 3px solid transparent;
    border-radius: 7px;
    text-align: left;
    padding: 9px 12px;
    font-size: 13px;
    font-weight: 500;
}}

QPushButton[navItem="true"]:hover {{
    background-color: #1B202C;
    color: {c['text']};
}}

QPushButton[navItem="true"][active="true"] {{
    background-color: #1D2538;
    color: #FFFFFF;
    border-left: 3px solid {c['accent']};
    font-weight: 600;
}}

QLabel#NavSection {{
    background: transparent;
    color: {c['text_muted']};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 6px 12px 2px 12px;
}}

/* Заголовок страницы */
QLabel#PageTitle {{
    background: transparent;
    color: {c['text']};
    font-size: 19px;
    font-weight: 700;
}}

QLabel#PageSubtitle {{
    background: transparent;
    color: {c['text_sec']};
    font-size: 12px;
}}

/* Карточки секций */
QFrame#SectionCard {{
    background-color: {c['card']};
    border: 1px solid {c['card_border']};
    border-radius: 10px;
}}

QFrame#SectionCard QLabel {{
    background: transparent;
}}

QFrame#SectionCard > QWidget {{
    background: transparent;
}}

QLabel#SectionTitle {{
    background: transparent;
    color: {c['text']};
    font-size: 13px;
    font-weight: 600;
}}

QLabel#HintLabel {{
    background: transparent;
    color: {c['text_muted']};
    font-size: 11.5px;
}}

QLabel#FieldLabel {{
    background: transparent;
    color: {c['text_sec']};
    font-size: 12.5px;
}}

/* Поля ввода */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {c['input_bg']};
    color: {c['text']};
    border: 1px solid {c['input_border']};
    border-radius: 6px;
    padding: 6px 9px;
    min-height: 20px;
    selection-background-color: {c['accent']};
    selection-color: #FFFFFF;
}}

QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border-color: #3B445B;
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {c['input_focus']};
    background-color: #121723;
}}

QLineEdit[dragOver="true"] {{
    border: 1.5px dashed {c['accent']};
    background-color: #16213A;
}}

QLineEdit[mono="true"] {{
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 12.5px;
    padding: 5px 6px;
}}

QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {c['text_muted']};
    background-color: #12151C;
    border-color: #1F2430;
}}

QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 18px;
    background: transparent;
    border: none;
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {c['card']};
    color: {c['text']};
    border: 1px solid {c['btn_border']};
    selection-background-color: #243352;
    selection-color: #FFFFFF;
    outline: 0;
    padding: 4px;
}}

/* Кнопки */
QPushButton {{
    background-color: {c['btn_bg']};
    color: {c['text']};
    border: 1px solid {c['btn_border']};
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 500;
    min-height: 20px;
}}

QPushButton:hover {{
    background-color: {c['btn_hover']};
    border-color: #414B66;
}}

QPushButton:pressed {{
    background-color: #1A1F2D;
}}

QPushButton:disabled {{
    background-color: #161A23;
    color: {c['text_muted']};
    border-color: #222736;
}}

QPushButton[variant="primary"] {{
    background-color: {c['accent']};
    color: #FFFFFF;
    border: 1px solid #4E8FF8;
    font-weight: 600;
    padding: 9px 18px;
}}

QPushButton[variant="primary"]:hover {{
    background-color: {c['accent_hover']};
}}

QPushButton[variant="primary"]:pressed {{
    background-color: {c['accent_pressed']};
}}

QPushButton[variant="primary"]:disabled {{
    background-color: #1E2E4D;
    color: #7D95BD;
    border-color: #24385E;
}}

QPushButton[variant="danger"] {{
    background-color: #2A1619;
    color: #FCA5A5;
    border: 1px solid #5C232A;
    font-weight: 600;
}}

QPushButton[variant="danger"]:hover {{
    background-color: {c['danger']};
    color: #FFFFFF;
    border-color: {c['danger']};
}}

QPushButton[variant="danger"]:disabled {{
    background-color: #181B22;
    color: #555D70;
    border-color: #242937;
}}

QPushButton[variant="ghost"] {{
    background-color: transparent;
    border: 1px solid transparent;
    color: {c['text_sec']};
    padding: 5px 10px;
}}

QPushButton[variant="ghost"]:hover {{
    background-color: #1F2433;
    color: {c['text']};
}}

QPushButton[chip="true"] {{
    background-color: #141822;
    border: 1px solid #2A3142;
    border-radius: 14px;
    padding: 4px 11px;
    font-size: 12px;
    color: {c['text_sec']};
}}

QPushButton[chip="true"]:hover {{
    background-color: #1F2638;
    color: {c['text']};
    border-color: #3B4968;
}}

QPushButton[chip="true"][selected="true"] {{
    background-color: #1D3154;
    border-color: {c['accent']};
    color: #FFFFFF;
}}

/* Чекбоксы и радиокнопки */
QCheckBox, QRadioButton {{
    background: transparent;
    color: {c['text']};
    spacing: 8px;
}}

QCheckBox:disabled, QRadioButton:disabled {{
    color: {c['text_muted']};
}}

QRadioButton::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 8px;
    border: 1.5px solid #4B556B;
    background-color: {c['input_bg']};
}}

QRadioButton::indicator:checked {{
    width: 8px;
    height: 8px;
    border-radius: 8px;
    border: 4px solid {c['accent']};
    background-color: #FFFFFF;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1.5px solid #4B556B;
    background-color: {c['input_bg']};
}}

QCheckBox::indicator:hover {{
    border-color: #6B7794;
}}

QCheckBox::indicator:checked {{
    background-color: {c['accent']};
    border-color: {c['accent']};
}}

/* Слайдер */
QSlider::groove:horizontal {{
    height: 5px;
    background: #252C3D;
    border-radius: 2.5px;
}}

QSlider::sub-page:horizontal {{
    background: {c['accent']};
    border-radius: 2.5px;
}}

QSlider::handle:horizontal {{
    background: #FFFFFF;
    border: 2px solid {c['accent']};
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 8px;
}}

QSlider::handle:horizontal:hover {{
    background: #DBEAFE;
}}

/* Прогресс-бар */
QProgressBar {{
    background-color: #1E2330;
    border: none;
    border-radius: 3px;
    min-height: 7px;
    max-height: 7px;
    text-align: center;
}}

QProgressBar::chunk {{
    background-color: {c['accent']};
    border-radius: 3px;
}}

/* Списки и консоль */
QListWidget, QPlainTextEdit {{
    background-color: {c['input_bg']};
    color: {c['text']};
    border: 1px solid {c['input_border']};
    border-radius: 7px;
    padding: 4px;
    outline: 0;
}}

QListWidget::item {{
    padding: 5px 8px;
    border-radius: 4px;
}}

QListWidget::item:selected {{
    background-color: #213456;
    color: #FFFFFF;
}}

QPlainTextEdit#LogConsole {{
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 11.5px;
    background-color: #0B0D12;
    border: 1px solid #1E2330;
    border-radius: 8px;
    padding: 6px 8px;
}}

/* Нижняя панель активности */
QFrame#BottomDock {{
    background-color: {c['sidebar']};
    border-top: 1px solid {c['divider']};
}}

QLabel#StatusPill {{
    background-color: #142B23;
    color: #34D399;
    border: 1px solid #1F4E3E;
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
}}

QLabel#StatusPill[mode="cpu"] {{
    background-color: #2C2214;
    color: #FBBF24;
    border: 1px solid #523B1B;
}}

/* Скроллбары */
QScrollArea {{
    border: none;
    background: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px 1px;
}}

QScrollBar::handle:vertical {{
    background: #2C3346;
    border-radius: 4px;
    min-height: 28px;
}}

QScrollBar::handle:vertical:hover {{
    background: #3F4A65;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 9px;
    margin: 1px 2px;
}}

QScrollBar::handle:horizontal {{
    background: #2C3346;
    border-radius: 4px;
    min-width: 28px;
}}

QSplitter::handle {{
    background-color: {c['divider']};
    height: 2px;
}}

QSplitter::handle:hover {{
    background-color: {c['accent']};
}}
"""


def apply_app_theme(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.Window, QtGui.QColor(COLORS["bg"]))
    pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor(COLORS["text"]))
    pal.setColor(QtGui.QPalette.Base, QtGui.QColor(COLORS["input_bg"]))
    pal.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(COLORS["card"]))
    pal.setColor(QtGui.QPalette.Text, QtGui.QColor(COLORS["text"]))
    pal.setColor(QtGui.QPalette.Button, QtGui.QColor(COLORS["btn_bg"]))
    pal.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(COLORS["text"]))
    pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor(COLORS["accent"]))
    pal.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor("#FFFFFF"))
    app.setPalette(pal)
    app.setStyleSheet(build_stylesheet())
