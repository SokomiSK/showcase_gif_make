"""Paleta de colores propia, que protege los colores chicos pero importantes."""
import cv2
import numpy as np

from .colores import dividir_colores
from .mascara import es_piel

# Parte de la paleta reservada para la zona que marcó el usuario.
RESERVA_PRIORIDAD = 0.25
# Cuánto más pesan los tonos de piel: en un degradado de piel los saltos se notan enseguida.
PESO_PIEL = 3.0
FOTOGRAMAS_MUESTRA = 24


def _histograma(piezas, zonas=None) -> tuple[np.ndarray, np.ndarray]:
    """Agrupa colores parecidos (5 bits por canal). Devuelve su promedio y su cantidad."""
    # Se acumulan las mismas muestras de a un cuadro, sin juntar todas las
    # imágenes ni convertir los tres canales completos a enteros de 64 bits.
    cantidad = np.zeros(32768, np.int64)
    sumas = np.zeros((3, 32768))
    for pixeles in _pixeles(piezas, zonas):
        rojo, verde, azul = pixeles.T
        indice = (rojo >> 3).astype(np.intp)
        indice <<= 5
        indice |= verde >> 3
        indice <<= 5
        indice |= azul >> 3
        cantidad += np.bincount(indice, minlength=32768)
        for suma, canal in zip(sumas, (rojo, verde, azul)):
            suma += np.bincount(indice, weights=canal, minlength=32768)
    usados = cantidad > 0
    return sumas[:, usados].T / cantidad[usados, None], cantidad[usados].astype(float)


def _lab(rgb: np.ndarray) -> np.ndarray:
    # En Lab las distancias se parecen más a las diferencias que percibe el ojo.
    return cv2.cvtColor((rgb[None] / 255).astype(np.float32), cv2.COLOR_RGB2LAB)[0]


def _agrupar(colores: np.ndarray, cantidad: np.ndarray, n: int) -> np.ndarray:
    """Reduce a `n` colores por cortes de mínima varianza."""
    if len(colores) <= n:
        return colores
    lab = _lab(colores)
    # La raíz evita que un fondo enorme se quede con casi toda la paleta.
    peso = np.sqrt(cantidad) * np.where(es_piel(colores[None].astype(np.uint8))[0], PESO_PIEL, 1)

    cajas = dividir_colores(lab, peso, n)
    return np.array([np.average(colores[i], axis=0, weights=peso[i]) for i in cajas])


def _pixeles(piezas, zonas=None):
    for i, fotogramas in enumerate(piezas):
        if zonas is not None and zonas[i] is None:
            continue
        indices = np.linspace(0, len(fotogramas) - 1, min(FOTOGRAMAS_MUESTRA, len(fotogramas)))
        for f in indices.round().astype(int):
            yield fotogramas[f].reshape(-1, 3) if zonas is None else fotogramas[f][zonas[i]]


class Paletas:
    """Calcula paletas de distinto tamaño, comunes a todas las piezas.

    Cada pieza son sus fotogramas RGB. `zonas` marca lo prioritario, como los ojos.
    """

    def __init__(self, piezas, zonas=None):
        self._general = _histograma(piezas)
        self._prioridad = None
        if zonas is not None:
            prioridad = _histograma(piezas, zonas)
            if len(prioridad[0]):
                self._prioridad = prioridad

    def crear(self, n: int) -> np.ndarray:
        """Devuelve una imagen RGBA de 16x16, el formato que espera FFmpeg."""
        # Un lugar de los 256 se reserva para «este píxel no cambió». Si todos llevan color, FFmpeg
        # reescribe la zona entera en cada fotograma y el GIF pesa más del doble.
        n = min(n, 255)
        fijos = np.empty((0, 3))
        if self._prioridad is not None:
            fijos = _agrupar(*self._prioridad, max(1, int(n * RESERVA_PRIORIDAD)))
        colores = np.concatenate([fijos, _agrupar(*self._general, n - len(fijos))])
        colores = np.clip(np.rint(colores), 0, 255).astype(np.uint8)

        # Los lugares que sobran repiten el primer color, así no suman colores nuevos.
        paleta = np.full((256, 4), 255, np.uint8)
        paleta[:, :3] = colores[0]
        paleta[:len(colores), :3] = colores
        return paleta.reshape(16, 16, 4)
