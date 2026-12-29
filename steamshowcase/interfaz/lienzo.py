"""Lienzo para marcar zonas sobre la imagen y ver la animación."""
from dataclasses import replace

import cv2
import numpy as np
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..motor.parpadeo import curva
from . import tema
from .vista_previa import FONDO, MARGEN

COLORES = {"personaje": tema.ACENTO_CLARO}

# Lo que se pide según cuántas líneas de la cara hay trazadas.
GUIA_LINEAS = ("Línea 1 de 3: arrastra de lado a lado de la cara, justo por encima de los ojos.",
               "Línea 2 de 3: otra igual, justo por debajo de los ojos.",
               "Línea 3 de 3: de la frente al mentón, por el medio de la cara.",
               "Si algo quedó corrido, arrastra la punta de una línea. Para repetirlas, pulsa otra vez «Marcar la cara».")


def a_qimage(pixeles: np.ndarray) -> QImage:
    alto, ancho = pixeles.shape[:2]
    # Qt mantiene vivo el búfer de NumPy mientras se muestra el cuadro.
    datos = np.ascontiguousarray(pixeles)
    return QImage(datos.data, ancho, alto, ancho * 4, QImage.Format.Format_RGBA8888)


class Lienzo(QWidget):
    zona_pintada = Signal(str, object)  # nombre de la zona y máscara nueva
    punto = Signal(float, float)  # como fracción de la imagen
    ojo_movido = Signal(int, object)  # número del ojo y sus puntos nuevos
    lineas_listas = Signal()  # las tres de la cara están trazadas, o se movió una

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 420)
        self.setMouseTracking(True)
        self.imagen: np.ndarray | None = None
        self.zonas: dict[str, np.ndarray] = {}
        self.colores = dict(COLORES)
        self.activa = "personaje"
        self.herramienta = "pincel"  # pincel, poligono, puntos, ojos o lineas
        self.quitar = False
        self.tamano = 40  # diámetro del pincel, en píxeles de la imagen
        self.ojos, self.ojo_activo = (), 0
        self.ver_zonas = True  # al marcar ojos se ocultan, para ver el dibujo y sus colores
        self.ver_tonos = False  # las muestras de piel del ojo elegido
        self.marcas = []  # clics del ojo que se está marcando
        self._agarrado = None  # ojo y punto que se arrastran
        self.lineas = []  # las tres de la cara: cada una, dos puntos
        self._punta = None  # línea y extremo que se arrastran
        self.generar = None  # función que devuelve el fotograma actual, o None al editar
        self.aviso = ""  # texto que se muestra sobre la animación
        self._fps = 25
        self._base = None
        self._capa = None
        self._trazo = None
        self._ultimo = None
        self._poligono: list[QPointF] = []
        self._cursor = None
        self._zoom, self._centro, self._paneo = 1.0, QPointF(0.5, 0.5), None
        self._reloj = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self.update)

    # --- Datos ---

    def poner_imagen(self, imagen: np.ndarray) -> None:
        self.imagen, self._base = imagen, a_qimage(imagen)
        self._zoom, self._centro = 1.0, QPointF(0.5, 0.5)
        self.marcas, self._agarrado = [], None
        self.lineas, self._punta = [], None
        self._poligono.clear()

    def poner_zonas(self, zonas: dict[str, np.ndarray]) -> None:
        self.zonas, self._capa = zonas, None
        self.update()

    def animar(self, generar, fps: int = 25) -> None:
        """`generar` recibe los segundos transcurridos. Con None se vuelve a editar."""
        if generar is not None and self.generar is None:
            self._reloj.start()
        self.generar, self._fps = generar, fps
        self._poligono.clear()
        self._timer.stop()
        if generar is not None:
            self._timer.start(1000 // fps)
        self.update()

    def cambiar_modo(self, **valores) -> None:
        for nombre, valor in valores.items():
            setattr(self, nombre, valor)
        self._poligono.clear()
        self._capa = None
        self.update()

    # --- Geometría ---

    def _rect(self) -> QRectF:
        """Rectángulo que ocupa la imagen en pantalla."""
        alto, ancho = self.imagen.shape[:2]
        k = min((self.width() - 2 * MARGEN) / ancho, (self.height() - 2 * MARGEN) / alto) * self._zoom
        w, h = ancho * k, alto * k
        return QRectF(self.width() / 2 - self._centro.x() * w, self.height() / 2 - self._centro.y() * h, w, h)

    def _a_fraccion(self, p: QPointF) -> QPointF:
        r = self._rect()
        return QPointF((p.x() - r.x()) / r.width(), (p.y() - r.y()) / r.height())

    def _a_pantalla(self, x: float, y: float) -> QPointF:
        r = self._rect()
        return QPointF(r.x() + x * r.width(), r.y() + y * r.height())

    def _a_pixel(self, f: QPointF) -> tuple[int, int]:
        alto, ancho = self.imagen.shape[:2]
        return round(f.x() * ancho), round(f.y() * alto)

    # --- Dibujo ---

    def _pintar_zonas(self) -> QImage:
        """Mezcla las zonas en una sola capa. La activa se ve más que el resto."""
        alto, ancho = self.imagen.shape[:2]
        capa = np.zeros((alto, ancho, 4), np.uint8)
        visibles = [n for n in self.zonas if n not in ("personaje", self.activa)] + [self.activa]
        if self.activa == "personaje":
            visibles = ["personaje"]
        for nombre in visibles:
            mascara = self._trazo if nombre == self.activa and self._trazo is not None else self.zonas.get(nombre)
            if mascara is not None:
                c = QColor(self.colores[nombre])
                capa[mascara > 0] = (c.red(), c.green(), c.blue(), 125 if nombre == self.activa else 55)
        return a_qimage(capa)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), FONDO)
        if self.imagen is None:
            p.setPen(QColor(tema.TENUE))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Arrastra aquí una imagen PNG o JPG")
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        destino = self._rect()
        if self.generar is not None:
            cuadro = a_qimage(self.generar(self._reloj.elapsed() / 1000))
            p.drawImage(destino, cuadro, QRectF(cuadro.rect()))
            if self.aviso:
                self._dibujar_aviso(p, self.aviso)
            return
        p.drawImage(destino, self._base, QRectF(self._base.rect()))
        if self.ver_zonas:
            if self._capa is None:
                self._capa = self._pintar_zonas()
            p.drawImage(destino, self._capa, QRectF(self._capa.rect()))
        self._dibujar_ojos(p)
        if self.herramienta == "lineas":
            self._dibujar_lineas(p)
        self._dibujar_poligono(p)
        if self._cursor is not None and self.herramienta == "pincel":
            radio = self.tamano / 2 * destino.width() / self.imagen.shape[1]
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#ff7b72" if self.quitar else "#ffffff"), 1.5))
            p.drawEllipse(self._cursor, radio, radio)

    def _dibujar_aviso(self, p: QPainter, texto: str) -> None:
        caja = QRectF(0, 0, self.width(), 64)
        p.fillRect(caja, QColor(0, 0, 0, 200))
        p.setPen(QColor(tema.AVISO))
        p.drawText(caja.adjusted(12, 6, -12, -6),
                   Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, texto)

    def _dibujar_lineas(self, p: QPainter) -> None:
        for linea in self.lineas:
            a, b = (self._a_pantalla(*q) for q in linea)
            for tono, grosor in ((QColor(0, 0, 0, 160), 4), (QColor(tema.AVISO), 2)):
                p.setPen(QPen(tono, grosor))
                p.drawLine(a, b)
            self._dibujar_puntos(p, linea, tema.AVISO)
        self._dibujar_aviso(p, GUIA_LINEAS[min(len(self.lineas) - (self._punta is not None and self._punta[2]), 3)])

    def _dibujar_ojos(self, p: QPainter) -> None:
        """La curva que se va a animar. Los puntos solo se ven al editar, y huecos para no tapar el ojo."""
        r = self._rect()
        p.setBrush(Qt.BrushStyle.NoBrush)
        for n, ojo in enumerate(self.ojos):
            for puntos, color in ((ojo.abierto, "#ffffff"), (ojo.cerrado, "#ffd33d")):
                if len(puntos) > 1:
                    linea = QPolygonF([QPointF(r.x() + x, r.y() + y) for x, y in curva(puntos, r.width(), r.height())])
                    # Un borde oscuro debajo, para que se distinga sobre piel clara.
                    for tono, grosor in ((QColor(0, 0, 0, 150), 3), (QColor(color), 1.2)):
                        p.setPen(QPen(tono, grosor))
                        p.drawPolyline(linea)
                if self.herramienta == "ojos" and n == self.ojo_activo:
                    self._dibujar_puntos(p, puntos, color)
            if n == self.ojo_activo and self.ver_tonos:
                # Dónde se tomó cada color, relleno con ese color.
                for x, y, *color in ojo.tonos:
                    p.setPen(QPen(QColor("#ffffff"), 2))
                    p.setBrush(QColor(*color))
                    p.drawEllipse(self._a_pantalla(x, y), 6, 6)
                p.setBrush(Qt.BrushStyle.NoBrush)
        self._dibujar_puntos(p, self.marcas, "#ffffff")

    def _dibujar_puntos(self, p: QPainter, puntos, color: str) -> None:
        for tono, grosor in ((QColor(0, 0, 0, 180), 4), (QColor(color), 2)):
            p.setPen(QPen(tono, grosor))
            for q in puntos:
                p.drawEllipse(self._a_pantalla(*q), 5, 5)

    def _dibujar_poligono(self, p: QPainter) -> None:
        if self._poligono:
            puntos = [self._a_pantalla(q.x(), q.y()) for q in self._poligono]
            if self._cursor is not None:
                puntos.append(self._cursor)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#ff7b72" if self.quitar else "#ffffff"), 1.5, Qt.PenStyle.DashLine))
            p.drawPolyline(QPolygonF(puntos))

    # --- Mouse ---

    def _agarrar(self, lugar: QPointF) -> bool:
        """Toma el punto del ojo elegido que esté bajo el cursor."""
        ojo = self.ojos[self.ojo_activo]
        cerca = [((self._a_pantalla(*q) - lugar).manhattanLength(), q) for q in (*ojo.abierto, *ojo.cerrado)]
        if not cerca or min(cerca)[0] > 14:
            return False
        self._agarrado = ojo, min(cerca)[1]
        return True

    def _arrastrar(self, f: QPointF) -> None:
        ojo, viejo = self._agarrado
        nuevo = min(1.0, max(0.0, f.x())), min(1.0, max(0.0, f.y()))
        # Las esquinas son de los dos párpados: se mueven juntas.
        lineas = [tuple(nuevo if q == viejo else q for q in linea) for linea in (ojo.abierto, ojo.cerrado)]
        ojos = list(self.ojos)
        ojos[self.ojo_activo] = replace(ojo, abierto=lineas[0], cerrado=lineas[1])
        self.ojos = tuple(ojos)

    def _empezar_linea(self, lugar: QPointF) -> None:
        """Toma la punta que esté bajo el cursor. Si no hay ninguna, empieza una línea nueva."""
        puntas = [((self._a_pantalla(*q) - lugar).manhattanLength(), i, j)
                  for i, linea in enumerate(self.lineas) for j, q in enumerate(linea)]
        if puntas and min(puntas)[0] <= 14:
            self._punta = (*min(puntas)[1:], False)
        elif len(self.lineas) < 3:
            f = self._a_fraccion(lugar)
            self.lineas = [*self.lineas, ((f.x(), f.y()),) * 2]
            self._punta = len(self.lineas) - 1, 1, True

    def _mover_punta(self, f: QPointF) -> None:
        i, j, _ = self._punta
        linea = list(self.lineas[i])
        linea[j] = min(1.0, max(0.0, f.x())), min(1.0, max(0.0, f.y()))
        self.lineas[i] = tuple(linea)

    def _soltar_punta(self) -> None:
        (i, _, nueva), self._punta = self._punta, None
        a, b = (self._a_pantalla(*q) for q in self.lineas[i])
        if nueva and (a - b).manhattanLength() < 20:
            self.lineas.pop()  # fue un clic, no un trazo
        elif len(self.lineas) == 3:
            self.lineas_listas.emit()
        self.update()

    def _mascara_activa(self) -> np.ndarray:
        actual = self.zonas.get(self.activa)
        return actual.copy() if actual is not None else np.zeros(self.imagen.shape[:2], np.uint8)

    def mousePressEvent(self, evento):
        if self.imagen is None:
            return
        self.setFocus()
        if evento.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._paneo = evento.position()
        elif evento.button() == Qt.MouseButton.LeftButton and self.generar is None:
            f = self._a_fraccion(evento.position())
            if self.herramienta == "pincel":
                self._trazo, self._ultimo = self._mascara_activa(), f
                self._pincelada(f)
            elif self.herramienta == "poligono":
                self._poligono.append(f)
                self.update()
            elif self.herramienta == "lineas":
                self._empezar_linea(evento.position())
                self.update()
            elif self.herramienta == "ojos" and self._agarrar(evento.position()):
                pass
            elif 0 <= f.x() < 1 and 0 <= f.y() < 1:
                self.punto.emit(f.x(), f.y())

    def mouseMoveEvent(self, evento):
        if self.imagen is None:
            return
        self._cursor = evento.position()
        if self._paneo is not None:
            r, d = self._rect(), evento.position() - self._paneo
            self._centro -= QPointF(d.x() / r.width(), d.y() / r.height())
            self._paneo = evento.position()
        elif self._punta is not None:
            self._mover_punta(self._a_fraccion(evento.position()))
        elif self._agarrado is not None:
            self._arrastrar(self._a_fraccion(evento.position()))
        elif self._trazo is not None:
            self._pincelada(self._a_fraccion(evento.position()))
        self.update()

    def mouseReleaseEvent(self, evento):
        if evento.button() != Qt.MouseButton.LeftButton:
            self._paneo = None
        elif self._punta is not None:
            self._soltar_punta()
        elif self._agarrado is not None:
            (antes, _), self._agarrado = self._agarrado, None
            if self.ojos[self.ojo_activo] != antes:
                self.ojo_movido.emit(self.ojo_activo, self.ojos[self.ojo_activo])
        elif self._trazo is not None:
            trazo, self._trazo = self._trazo, None
            self.zona_pintada.emit(self.activa, trazo)

    def mouseDoubleClickEvent(self, evento):
        if self._poligono:
            self._cerrar_poligono()
        else:
            # Dos clics rápidos también cuentan como dos pinceladas o dos puntos.
            self.mousePressEvent(evento)

    def keyPressEvent(self, evento):
        if evento.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._cerrar_poligono()
        elif evento.key() == Qt.Key.Key_Escape:
            self._poligono.clear()
            self.update()
        else:
            super().keyPressEvent(evento)

    def leaveEvent(self, _):
        self._cursor = None
        self.update()

    def wheelEvent(self, evento):
        if self.imagen is None:
            return
        antes = self._a_fraccion(evento.position())
        self._zoom = min(12.0, max(1.0, self._zoom * 1.15 ** (evento.angleDelta().y() / 120)))
        if self._zoom == 1:
            self._centro = QPointF(0.5, 0.5)
        else:
            self._centro += antes - self._a_fraccion(evento.position())
        self.update()

    def _pincelada(self, f: QPointF) -> None:
        cv2.line(self._trazo, self._a_pixel(self._ultimo), self._a_pixel(f),
                 0 if self.quitar else 255, max(1, self.tamano))
        self._ultimo, self._capa = f, None
        self.update()

    def _cerrar_poligono(self) -> None:
        puntos, self._poligono = self._poligono, []
        if len(puntos) >= 3:
            mascara = self._mascara_activa()
            cv2.fillPoly(mascara, [np.array([self._a_pixel(q) for q in puntos], np.int32)],
                         0 if self.quitar else 255)
            self.zona_pintada.emit(self.activa, mascara)
        self.update()
