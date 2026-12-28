"""Vista previa en bucle que imita el expositor de Steam."""
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QRegion
from PySide6.QtWidgets import QWidget

from ..motor.dividir import Corte
from ..motor.medios import Clip, alto_proporcional
from . import tema

FONDO = QColor(tema.HUNDIDO)
PANEL = QColor(tema.PANEL)
MARGEN = 16


class VistaPrevia(QWidget):
    """Dibuja la imagen bajo los cortes. No recalcula nada: solo la ubica y la recorta."""

    movida = Signal(int, int)  # posición nueva de la imagen, en píxeles del lienzo
    zoom = Signal(float, float, float)  # factor y punto del lienzo que queda quieto
    zona_marcada = Signal(object)  # (x, y, ancho, alto) como fracción de la imagen

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 420)
        self.clip: Clip | None = None
        self.corte: Corte | None = None
        self.zona = None
        self.fps = None
        self.marcando = False
        self._medidas = (1, 1)
        self._mapas: dict[int, QPixmap] = {}
        self._arrastre = None
        self._trazo = None
        self._reloj = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self.update)

    def poner_clip(self, clip: Clip | None, medidas: tuple[int, int]) -> None:
        """`medidas` es el tamaño original; el clip puede venir reducido."""
        self.clip, self._medidas = clip, medidas
        self._mapas.clear()
        self._reloj.start()
        self._timer.stop()
        if clip is not None and clip.animado:
            self._timer.start(1000 // max(clip.fps, 1))
        self.update()

    def configurar(self, corte: Corte, fps: int | None, zona) -> None:
        self.corte, self.fps, self.zona = corte, fps, zona
        self.update()

    def marcar(self, activo: bool) -> None:
        self.marcando = activo
        self.setCursor(Qt.CursorShape.CrossCursor if activo else Qt.CursorShape.ArrowCursor)

    def _mapa(self) -> QPixmap:
        """Fotograma que toca ahora. Se convierte una vez y se guarda para el resto del bucle."""
        clip = self.clip
        fps = min(self.fps or clip.fps, clip.fps)
        cantidad = max(1, round(clip.cantidad * fps / clip.fps))
        i = (self._reloj.elapsed() * fps // 1000) % cantidad * clip.cantidad // cantidad
        if i not in self._mapas:
            datos = clip.fotogramas[i]
            memoria = datos.data if datos.flags.c_contiguous else datos.tobytes()
            imagen = QImage(memoria, clip.ancho, clip.alto, clip.ancho * 4,
                            QImage.Format.Format_RGBA8888)
            self._mapas[i] = QPixmap.fromImage(imagen)
        return self._mapas[i]

    def _transformacion(self) -> tuple[float, QPointF]:
        """Escala y origen para pasar del lienzo a la pantalla."""
        c = self.corte
        escala = min((self.width() - 2 * MARGEN) / c.ancho, (self.height() - 2 * MARGEN) / c.alto, 1.0)
        return escala, QPointF((self.width() - c.ancho * escala) / 2, (self.height() - c.alto * escala) / 2)

    def _al_lienzo(self, punto: QPointF) -> QPointF:
        escala, origen = self._transformacion()
        return (punto - origen) / escala

    def _rect_imagen(self) -> QRectF:
        ancho = self.corte.ancho_imagen
        return QRectF(self.corte.x, self.corte.y, ancho, alto_proporcional(*self._medidas, ancho))

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), FONDO)
        if self.clip is None or self.corte is None:
            p.setPen(QColor(tema.TENUE))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Arrastra aquí una imagen, un GIF o un video")
            return
        escala, origen = self._transformacion()
        p.translate(origen)
        p.scale(escala, escala)
        c = self.corte
        p.fillRect(QRectF(-8, -8, c.ancho + 16, c.alto + 16), PANEL)

        # Solo se pinta dentro de las piezas: la separación queda tapada, igual que en Steam.
        region = QRegion()
        for inicio, fin in c.tramos:
            region += QRegion(inicio, 0, fin - inicio, c.alto)
        p.save()
        p.setClipRegion(region)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        mapa = self._mapa()
        imagen = self._rect_imagen()
        p.drawPixmap(imagen, mapa, QRectF(mapa.rect()))
        p.restore()

        zona = self._trazo or self.zona
        if zona:
            lapiz = QPen(QColor(tema.ACENTO_CLARO), 2, Qt.PenStyle.DashLine)
            lapiz.setCosmetic(True)
            p.setPen(lapiz)
            x, y, ancho, alto = zona
            p.drawRect(QRectF(imagen.x() + x * imagen.width(), imagen.y() + y * imagen.height(),
                              ancho * imagen.width(), alto * imagen.height()))

    def mousePressEvent(self, evento):
        if self.clip is None or evento.button() != Qt.MouseButton.LeftButton:
            return
        self._arrastre = (self._al_lienzo(evento.position()), self.corte.x, self.corte.y)

    def mouseMoveEvent(self, evento):
        if self._arrastre is None:
            return
        inicio, x, y = self._arrastre
        actual = self._al_lienzo(evento.position())
        if self.marcando:
            self._trazo = self._fraccion(QRectF(inicio, actual).normalized())
            self.update()
        else:
            self.movida.emit(round(x + actual.x() - inicio.x()), round(y + actual.y() - inicio.y()))

    def mouseReleaseEvent(self, _):
        self._arrastre = None
        if self._trazo:
            self.zona_marcada.emit(self._trazo)
        self._trazo = None

    def wheelEvent(self, evento):
        if self.clip is None:
            return
        punto = self._al_lienzo(evento.position())
        self.zoom.emit(1.05 ** (evento.angleDelta().y() / 120), punto.x(), punto.y())

    def _fraccion(self, rect: QRectF):
        """La zona se guarda relativa a la imagen para que la siga al moverla o escalarla."""
        imagen = self._rect_imagen()
        rect = rect.intersected(imagen)
        if rect.width() < 1 or rect.height() < 1:
            return None
        return ((rect.x() - imagen.x()) / imagen.width(), (rect.y() - imagen.y()) / imagen.height(),
                rect.width() / imagen.width(), rect.height() / imagen.height())
