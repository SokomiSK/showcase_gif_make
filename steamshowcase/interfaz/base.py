"""Lo que comparten las pestañas: tareas en segundo plano, historial y controles."""
import html

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import (QAbstractSpinBox, QComboBox, QGroupBox, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
                               QVBoxLayout, QWidget)

from .comparar import Comparacion
from .historial import Historial
from .tema import ERROR
from .tareas import Tarea


def fila(*controles) -> QWidget:
    caja = QWidget()
    orden = QHBoxLayout(caja)
    orden.setContentsMargins(0, 0, 0, 0)
    orden.setSpacing(8)
    for control in controles:
        orden.addWidget(control)
    return caja


def grupo(titulo: str, contenido) -> QGroupBox:
    caja = QGroupBox(titulo)
    caja.setLayout(contenido)
    contenido.setContentsMargins(10, 10, 10, 10)
    contenido.setSpacing(10)
    return caja


def nota(texto: str = "") -> QLabel:
    """Texto de ayuda, menos llamativo que los controles."""
    etiqueta = QLabel(texto, wordWrap=True)
    etiqueta.setProperty("tenue", True)
    return etiqueta


def principal(texto: str) -> QPushButton:
    """El botón más importante de la pestaña."""
    boton = QPushButton(texto)
    boton.setProperty("principal", True)
    return boton


def desplazable(*controles) -> QScrollArea:
    panel = QWidget()
    columna = QVBoxLayout(panel)
    columna.setContentsMargins(0, 4, 10, 4)
    columna.setSpacing(12)
    for control in controles:
        columna.addWidget(control)
    columna.addStretch()
    area = QScrollArea(widgetResizable=True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(panel)
    return area


class PestanaBase(QWidget):
    """Cada pestaña define `_mostrar_estado` y reparte sus controles con `_armar`."""

    def __init__(self, estado):
        super().__init__()
        self.tarea: Tarea | None = None
        self._despues = None  # qué hacer cuando la tarea actual termine bien
        self.estado = estado
        self.historial = Historial(estado)
        # Agrupa los cambios seguidos, así un arrastre se deshace de una vez.
        self._pausa = QTimer(self, singleShot=True, interval=400)
        self._pausa.timeout.connect(self._registrar)

        self.nombre = QLabel("Ningún archivo abierto", wordWrap=True)
        self.resultado = QLabel(wordWrap=True)
        self.resultado.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # Un nombre largo sin espacios no debe ensanchar el panel.
        for texto in (self.nombre, self.resultado):
            texto.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.deshacer = QPushButton("Deshacer", shortcut="Ctrl+Z")
        self.deshacer.clicked.connect(lambda: self._recorrer(self.historial.deshacer))
        self.rehacer = QPushButton("Rehacer", shortcut="Ctrl+Y")
        self.rehacer.clicked.connect(lambda: self._recorrer(self.historial.rehacer))
        self.restablecer = QPushButton("Restablecer")
        self.restablecer.clicked.connect(self._restablecer)
        self.barra = QProgressBar(maximum=100)
        self.cancelar = QPushButton("Cancelar")
        self.cancelar.clicked.connect(self._cancelar)
        self.ajustes = QWidget()

    def _armar(self, vista: QWidget, arriba: list, centro: QWidget, abajo: list) -> None:
        """Vista a la izquierda y panel a la derecha. Solo `centro` se desplaza."""
        columna = QVBoxLayout(self.ajustes)
        columna.setContentsMargins(0, 0, 0, 0)
        columna.setSpacing(10)
        for control in arriba:
            columna.addWidget(control)
        columna.addWidget(centro, 1)
        for control in abajo:
            columna.addWidget(control)
        for control in self.ajustes.findChildren(QWidget):
            if isinstance(control, (QAbstractSpinBox, QComboBox, QSlider)):
                control.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                control.installEventFilter(self)
        # El progreso y los mensajes quedan fuera del desplazamiento, siempre a la vista.
        derecha = QWidget()
        derecha.setFixedWidth(410)
        pie = QVBoxLayout(derecha)
        pie.setContentsMargins(0, 0, 0, 0)
        pie.setSpacing(10)
        pie.addWidget(self.ajustes, 1)
        pie.addWidget(fila(self.barra, self.cancelar))
        pie.addWidget(self.resultado)
        orden = QHBoxLayout(self)
        orden.setContentsMargins(14, 14, 14, 14)
        orden.setSpacing(16)
        orden.addWidget(vista, 1)
        orden.addWidget(derecha)

    def eventFilter(self, control, evento):
        # La rueda desplaza el panel: solo cambia un valor si ese control está en uso.
        if evento.type() == QEvent.Type.Wheel and not control.hasFocus():
            evento.ignore()
            return True
        return super().eventFilter(control, evento)

    # --- Historial ---

    def _poner_estado(self, nuevo) -> None:
        if nuevo != self.estado:
            self.estado = nuevo
            self._mostrar_estado()
            self._pausa.start()

    def _botones_historial(self) -> None:
        pendiente = self.estado != self.historial.estado
        self.deshacer.setEnabled(pendiente or self.historial.puede_deshacer)
        self.rehacer.setEnabled(not pendiente and self.historial.puede_rehacer)

    def _registrar(self) -> None:
        self._pausa.stop()
        self.historial.guardar(self.estado)
        self._botones_historial()

    def _recorrer(self, paso) -> None:
        self._registrar()  # incluye un cambio que aún no se había agrupado
        self.estado = paso()
        self._mostrar_estado()

    def _empezar_historial(self, estado) -> None:
        self._pausa.stop()
        self.estado = estado
        self.historial = Historial(estado)
        self._mostrar_estado()

    # --- Tareas ---

    def _iniciar(self, trabajo, al_terminar) -> None:
        self.resultado.clear()
        self.barra.setValue(0)
        self.tarea = Tarea(trabajo, self)
        self.tarea.progreso.connect(self._avanzar)
        self.tarea.lista.connect(al_terminar)
        self.tarea.fallo.connect(self._mostrar_fallo)
        self.tarea.pregunta.connect(self._comparar)
        self.tarea.finished.connect(self._terminar)
        self._activar()
        self.tarea.start()

    def _comparar(self, opciones) -> None:
        """Muestra las salidas posibles y le pasa la elegida a la tarea, que está esperando."""
        elegida = None
        try:
            ventana = Comparacion(opciones, self)
            ventana.exec()
            elegida = ventana.elegida
            ventana.deleteLater()
        finally:
            self.tarea.responder(elegida)  # pase lo que pase: sin respuesta esperaría para siempre

    def _avanzar(self, fraccion: float, texto: str) -> None:
        self.barra.setValue(round(fraccion * 100))
        self.barra.setFormat(f"{texto} - %p%")

    def _terminar(self) -> None:
        self.tarea.deleteLater()
        self.tarea = None
        self._activar()
        despues, self._despues = self._despues, None
        if despues:
            despues()

    def _cancelar(self) -> None:
        if self.tarea:
            self.tarea.cancelado.set()
            self.cancelar.setEnabled(False)

    def cerrar(self) -> None:
        """Espera a que la tarea en curso se detenga antes de cerrar la ventana."""
        if self.tarea:
            self.tarea.cancelado.set()
            self.tarea.wait()

    def _activar(self) -> None:
        ocupada = self.tarea is not None
        self.ajustes.setEnabled(not ocupada)
        self.vista.setEnabled(not ocupada)
        self.cancelar.setEnabled(ocupada)
        self.barra.setVisible(ocupada)
        self.cancelar.setVisible(ocupada)

    def _mostrar_fallo(self, texto: str) -> None:
        self.resultado.setText(f'<span style="color:{ERROR}">{html.escape(texto)}</span>')
