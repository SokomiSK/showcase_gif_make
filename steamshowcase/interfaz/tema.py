"""Colores y estilo del programa: ciruela oscuro, vino y magenta."""
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

FONDO = "#1a121c"
HUNDIDO = "#120c14"  # campos de texto y detrás de la imagen
PANEL = "#251a29"
BOTON = "#3a2840"
BORDE = "#4b3452"
TEXTO = "#f0e6ee"
TENUE = "#b09aae"
APAGADO = "#75637a"
ACENTO = "#b8326b"
ACENTO_CLARO = "#e0588f"
BIEN = "#8fd6a5"
ERROR = "#ff8a80"
AVISO = "#ffd479"

ESTILO = f"""
QGroupBox {{ background: {PANEL}; border: 1px solid {BORDE}; border-radius: 8px;
             margin-top: 26px; padding: 8px 6px 6px 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 2px; top: 4px;
                    color: {ACENTO_CLARO}; font-weight: bold; }}
QPushButton {{ background: {BOTON}; border: 1px solid {BORDE}; border-radius: 6px;
               padding: 5px 10px; min-height: 20px; }}
QPushButton:hover {{ border-color: {ACENTO_CLARO}; }}
QPushButton:pressed {{ background: {BORDE}; }}
QPushButton:checked {{ background: {ACENTO}; border-color: {ACENTO_CLARO}; color: white; font-weight: bold; }}
QPushButton:disabled {{ background: {PANEL}; color: {APAGADO}; border-color: {BOTON}; }}
QPushButton[principal="true"] {{ background: {ACENTO}; border-color: {ACENTO_CLARO}; color: white;
                                 font-weight: bold; padding: 9px 12px; }}
QPushButton[principal="true"]:hover {{ background: {ACENTO_CLARO}; }}
QPushButton[principal="true"]:disabled {{ background: {PANEL}; color: {APAGADO}; border-color: {BOTON}; }}
QLabel[tenue="true"] {{ color: {TENUE}; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {TENUE}; padding: 9px 18px; border-bottom: 3px solid transparent; }}
QTabBar::tab:hover {{ color: {TEXTO}; }}
QTabBar::tab:selected {{ color: {TEXTO}; border-bottom-color: {ACENTO_CLARO}; font-weight: bold; }}
QTabBar::tab:disabled {{ color: {APAGADO}; }}
QScrollArea {{ border: none; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 2px solid {TENUE}; border-radius: 4px; background: {HUNDIDO}; }}
QCheckBox::indicator:hover {{ border-color: {ACENTO_CLARO}; }}
QCheckBox::indicator:checked {{ background: {ACENTO_CLARO}; border-color: {TEXTO}; }}
QCheckBox::indicator:disabled {{ border-color: {BORDE}; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {BORDE}; }}
QSlider::sub-page:horizontal {{ border-radius: 2px; background: {ACENTO}; }}
QSlider::handle:horizontal {{ width: 14px; margin: -5px 0; border-radius: 7px; background: {TEXTO}; }}
QSlider::handle:horizontal:hover {{ background: {ACENTO_CLARO}; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{ background: {APAGADO}; }}
QProgressBar {{ background: {HUNDIDO}; border: 1px solid {BORDE}; border-radius: 6px; text-align: center; min-height: 22px; }}
QProgressBar::chunk {{ background: {ACENTO}; border-radius: 5px; }}
"""


def aplicar_tema(app: QApplication) -> None:
    app.setStyle("Fusion")
    paleta = QPalette()
    rol = QPalette.ColorRole
    for r, color in ((rol.Window, FONDO), (rol.Base, HUNDIDO), (rol.AlternateBase, PANEL), (rol.Button, BOTON),
                     (rol.WindowText, TEXTO), (rol.Text, TEXTO), (rol.ButtonText, TEXTO),
                     (rol.ToolTipBase, BOTON), (rol.ToolTipText, TEXTO), (rol.PlaceholderText, TENUE),
                     (rol.Highlight, ACENTO), (rol.HighlightedText, "#ffffff")):
        paleta.setColor(r, QColor(color))
    for r in (rol.WindowText, rol.Text, rol.ButtonText):
        paleta.setColor(QPalette.ColorGroup.Disabled, r, QColor(APAGADO))
    app.setPalette(paleta)
    app.setStyleSheet(ESTILO)
