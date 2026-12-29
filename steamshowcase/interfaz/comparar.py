"""Muestra lado a lado las salidas posibles cuando el GIF no entra en el peso con la calidad normal."""
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QSize, Qt
from PySide6.QtGui import QMovie
from PySide6.QtWidgets import (QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout,
                               QWidget)

from ..motor.config import BYTES_POR_MB

LADO = 440, 500  # espacio de cada opción en la ventana, en píxeles
ANCHO_TRES = 340  # con tres opciones, para que la ventana entre en una pantalla común


class Comparacion(QDialog):
    """Al aceptar, `elegida` es la opción que se va a guardar."""

    def __init__(self, opciones, padre=None):
        super().__init__(padre)
        self.setWindowTitle("Ajustar al límite")
        self.elegida, self._animaciones, self._areas, self.botones = None, [], [], []
        una = len(opciones) == 1
        self._lado = (ANCHO_TRES if len(opciones) > 2 else LADO[0]), LADO[1]
        texto = QLabel("Con la calidad normal, el GIF pasa del peso permitido. " +
                       ("Así quedaría para que entre:" if una else "Compara cómo quedaría y elige cuál guardar:"))
        columnas = QHBoxLayout()
        columnas.setSpacing(16)
        for opcion in opciones:
            columnas.addLayout(self._columna(opcion))
        self.real = QCheckBox("Ver a tamaño real")
        self.real.setToolTip("Para notar el grano y los colores. Al desplazar una, la otra la sigue.")
        self.real.toggled.connect(self._medir)
        no = QPushButton("No guardar")
        no.clicked.connect(self.reject)
        pie = QHBoxLayout()
        pie.addWidget(self.real)
        pie.addStretch()
        pie.addWidget(no)
        orden = QVBoxLayout(self)
        orden.setSpacing(12)
        orden.addWidget(texto)
        orden.addLayout(columnas, 1)
        orden.addLayout(pie)
        # Las dos muestran siempre el mismo pedazo del dibujo.
        for una_area in self._areas:
            for otra in self._areas:
                if otra is not una_area:
                    una_area.horizontalScrollBar().valueChanged.connect(otra.horizontalScrollBar().setValue)
                    una_area.verticalScrollBar().valueChanged.connect(otra.verticalScrollBar().setValue)
        self._medir(False)

    def _columna(self, opcion) -> QVBoxLayout:
        dibujo = QWidget()
        piezas = QHBoxLayout(dibujo)
        piezas.setContentsMargins(0, 0, 0, 0)
        piezas.setSpacing(4)
        for ruta in opcion.rutas:
            # Se lee entero a la memoria: con el archivo abierto, Windows no deja borrar la carpeta temporal.
            datos = QBuffer(self)
            datos.setData(QByteArray(ruta.read_bytes()))
            datos.open(QIODevice.OpenModeFlag.ReadOnly)
            animacion = QMovie(datos, QByteArray(b"gif"), self)
            animacion.jumpToFrame(0)
            self._animaciones.append((animacion, animacion.currentImage().size()))
            etiqueta = QLabel()
            etiqueta.setMovie(animacion)
            piezas.addWidget(etiqueta)
        area = QScrollArea(alignment=Qt.AlignmentFlag.AlignCenter)
        area.setFixedSize(self._lado[0] + 4, self._lado[1] + 4)
        area.setWidget(dibujo)
        self._areas.append(area)
        a = opcion.ajustes
        que = "Alisa el grano: se pierde algo de textura." if not a.grano else \
            "Omite los cambios de color muy leves: puede verse grano." if a.tolerancia else "Baja los FPS o los colores."
        datos = QLabel(f"<b>{a.fps} FPS, {a.colores} colores, {opcion.peso / BYTES_POR_MB:.1f} MB</b><br>{que}")
        datos.setWordWrap(True)
        boton = QPushButton("Guardar esta")
        boton.setAutoDefault(False)  # que Enter no elija por accidente
        boton.clicked.connect(lambda: self._elegir(opcion))
        self.botones.append(boton)
        columna = QVBoxLayout()
        for control in (area, datos, boton):
            columna.addWidget(control)
        return columna

    def _medir(self, real: bool) -> None:
        """A tamaño real, o reducido para que cada opción se vea entera."""
        cantidad = len(self._animaciones) // len(self._areas)  # piezas de cada opción
        ancho = sum(t.width() for _, t in self._animaciones[:cantidad]) + 4 * (cantidad - 1)
        alto = max(t.height() for _, t in self._animaciones)
        escala = 1 if real else min(1, self._lado[0] / ancho, self._lado[1] / alto)
        for animacion, medida in self._animaciones:
            animacion.stop()
            animacion.setScaledSize(QSize(max(1, int(medida.width() * escala)), max(1, int(medida.height() * escala))))
        for area in self._areas:
            area.widget().setFixedSize(int(ancho * escala) + 4, int(alto * escala))
        # Arrancan juntas desde el principio, para compararlas en el mismo momento.
        for animacion, _ in self._animaciones:
            animacion.start()

    def _elegir(self, opcion) -> None:
        self.elegida = opcion
        self.accept()
