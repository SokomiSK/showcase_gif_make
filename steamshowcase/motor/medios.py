"""Carga de imágenes, GIF y video en un formato común."""
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import ffmpeg
from .equipo import exigir_memoria
from .errores import ErrorShowcase

IMAGENES = {".png", ".jpg", ".jpeg"}

# Los fotogramas se guardan sin comprimir: este tope evita agotar la RAM.
MEMORIA_MAXIMA = 1_500_000_000
COPIAS_CLIP = 1.75  # al exportar conviven el clip RGBA y su copia RGB


@dataclass
class Clip:
    fotogramas: np.ndarray  # (cantidad, alto, ancho, 4) en RGBA de 8 bits
    fps: int

    @property
    def cantidad(self) -> int:
        return len(self.fotogramas)

    @property
    def alto(self) -> int:
        return self.fotogramas.shape[1]

    @property
    def ancho(self) -> int:
        return self.fotogramas.shape[2]

    @property
    def animado(self) -> bool:
        return self.cantidad > 1


def leer_imagen(ruta: Path) -> np.ndarray:
    """Devuelve la imagen en RGBA."""
    # cv2.imread falla con tildes en rutas de Windows; imdecode no tiene ese problema.
    datos = np.fromfile(ruta, np.uint8)
    imagen = cv2.imdecode(datos, cv2.IMREAD_UNCHANGED) if datos.size else None
    if imagen is None:
        raise ErrorShowcase(f"No se pudo leer la imagen: {ruta}")
    if imagen.ndim == 3 and imagen.shape[2] == 4:
        if imagen.dtype == np.uint16:
            imagen = (imagen // 257).astype(np.uint8)
        return cv2.cvtColor(imagen, cv2.COLOR_BGRA2RGBA)
    # Sin transparencia se relee en modo color: respeta la rotación de las fotos
    # y convierte grises y 16 bits a RGB de 8 bits.
    return cv2.cvtColor(cv2.imdecode(datos, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGBA)


def escalar(imagen: np.ndarray, ancho: int, alto: int) -> np.ndarray:
    if imagen.shape[1::-1] == (ancho, alto):
        return imagen
    modo = cv2.INTER_AREA if ancho < imagen.shape[1] else cv2.INTER_CUBIC
    if (imagen[..., 3] == 255).all():
        return cv2.resize(imagen, (ancho, alto), interpolation=modo)
    # Se multiplica por el alfa antes de escalar para que el color oculto
    # de las zonas transparentes no manche los bordes.
    flotante = imagen.astype(np.float32)
    flotante[..., :3] *= flotante[..., 3:] / 255
    flotante = cv2.resize(flotante, (ancho, alto), interpolation=modo)
    alfa = np.clip(flotante[..., 3:], 0, 255)
    flotante[..., :3] *= 255 / np.maximum(alfa, 1)
    return np.clip(np.rint(flotante), 0, 255).astype(np.uint8)


def alto_proporcional(ancho: int, alto: int, ancho_nuevo: int) -> int:
    return max(1, round(alto * ancho_nuevo / ancho))


def elegir_fps(fps_origen: float, permitidos: tuple[int, ...], maximo: int = 25) -> int:
    """Elige el FPS permitido más bajo que no pierda fotogramas, hasta `maximo`."""
    opciones = [f for f in permitidos if f <= maximo] or [permitidos[0]]
    return next((f for f in opciones if f >= fps_origen - 0.1), opciones[-1])


def cargar(ruta, permitidos: tuple[int, ...], ancho: int | None = None,
           fps: int | None = None, cancelado=None) -> Clip:
    """Carga un archivo y, si se pide, lo escala a `ancho` sin deformarlo."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ErrorShowcase(f"No existe el archivo: {ruta}")
    if ruta.suffix.lower() in IMAGENES:
        imagen = leer_imagen(ruta)
        if ancho:
            alto = alto_proporcional(imagen.shape[1], imagen.shape[0], ancho)
            exigir_memoria(40 * ancho * alto, " o reduce el zoom")
            imagen = escalar(imagen, ancho, alto)
        return Clip(imagen[None], fps or permitidos[-1])
    return _cargar_video(ruta, permitidos, ancho, fps, cancelado)


def medir(ruta) -> tuple[int, int]:
    """Ancho y alto originales de una imagen, GIF o video."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ErrorShowcase(f"No existe el archivo: {ruta}")
    if ruta.suffix.lower() in IMAGENES:
        return leer_imagen(ruta).shape[1::-1]
    # El primer fotograma da el tamaño real, ya con la rotación de los videos de celular.
    muestra = ffmpeg.ejecutar("ffmpeg", [
        "-i", str(ruta), "-map", "0:v:0", "-frames:v", "1",
        "-f", "image2pipe", "-c:v", "png", "pipe:1"])
    primera = cv2.imdecode(np.frombuffer(muestra, np.uint8), cv2.IMREAD_COLOR) if muestra else None
    if primera is None:
        raise ErrorShowcase(f"No se pudo leer el video: {ruta}")
    return primera.shape[1::-1]


def _cargar_video(ruta, permitidos, ancho, fps, cancelado) -> Clip:
    datos = json.loads(ffmpeg.ejecutar("ffprobe", [
        "-select_streams", "v:0", "-show_entries",
        "stream=avg_frame_rate,duration:format=duration", "-of", "json", "-i", str(ruta)]))
    if not datos.get("streams"):
        raise ErrorShowcase(f"El archivo no contiene video: {ruta}")
    pista = datos["streams"][0]
    numerador, denominador = pista.get("avg_frame_rate", "0/0").split("/")
    origen = float(Fraction(int(numerador), int(denominador))) if int(denominador) else 25.0
    duracion = float(pista.get("duration") or datos.get("format", {}).get("duration") or 0)
    fps = fps or elegir_fps(origen, permitidos)

    ancho_original, alto_original = medir(ruta)
    ancho = ancho or ancho_original
    alto = alto_proporcional(ancho_original, alto_original, ancho)

    if duracion * fps * ancho * alto * 4 > MEMORIA_MAXIMA:
        raise ErrorShowcase(
            f"El video dura {duracion:.1f} s y a {ancho}x{alto} px no cabe en memoria. "
            "Recórtalo a unos pocos segundos o reduce el zoom.")
    exigir_memoria(2 * duracion * fps * ancho * alto * 4, " o usa un video más corto")

    crudo = ffmpeg.ejecutar("ffmpeg", [
        "-i", str(ruta), "-map", "0:v:0",
        "-vf", f"fps={fps},scale={ancho}:{alto}:flags=lanczos,format=rgba",
        "-f", "rawvideo", "pipe:1"], cancelado=cancelado)
    fotogramas = np.frombuffer(crudo, np.uint8).reshape(-1, alto, ancho, 4)
    if not len(fotogramas):
        raise ErrorShowcase(f"El video no tiene fotogramas: {ruta}")
    return Clip(fotogramas, fps)
