"""Función 2: encuadra una imagen o animación y la corta en las piezas de un expositor."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .config import Config, Expositor
from .errores import ErrorShowcase
from .exportar import Informe, _nada, exportar
from .medios import Clip, alto_proporcional, escalar


@dataclass(frozen=True)
class Corte:
    """Cómo se ubica la imagen bajo las líneas de corte. Medidas en píxeles del lienzo."""
    expositor: Expositor
    alto: int
    separacion: int
    escala: float = 1.0  # con 1, la imagen ocupa justo el ancho del lienzo
    x: int = 0
    y: int = 0

    @property
    def ancho(self) -> int:
        """Ancho total: las piezas más los píxeles que Steam tapa entre ellas."""
        anchos = self.expositor.anchos
        return sum(anchos) + self.separacion * (len(anchos) - 1)

    @property
    def ancho_imagen(self) -> int:
        return max(1, round(self.ancho * self.escala))

    @property
    def tramos(self) -> list[tuple[int, int]]:
        """Inicio y fin horizontal de cada pieza dentro del lienzo."""
        tramos, inicio = [], 0
        for ancho in self.expositor.anchos:
            tramos.append((inicio, inicio + ancho))
            inicio += ancho + self.separacion
        return tramos


def llenar(corte: Corte, medidas: tuple[int, int]) -> Corte:
    """Corrige el encuadre para que la imagen (ancho, alto) cubra todo el lienzo, sin márgenes.

    Un margen vacío obligaría al GIF a redibujar cada fotograma entero.
    """
    corte = replace(corte, escala=max(1.0, corte.escala))
    alto = alto_proporcional(*medidas, corte.ancho_imagen)
    corte = replace(corte, alto=min(corte.alto, alto))
    return replace(corte, x=min(0, max(corte.ancho - corte.ancho_imagen, corte.x)),
                   y=min(0, max(corte.alto - alto, corte.y)))


def componer(clip: Clip, corte: Corte) -> Clip:
    """Coloca la imagen en el lienzo. Lo que no cubre queda transparente."""
    ancho = corte.ancho_imagen
    alto = alto_proporcional(clip.ancho, clip.alto, ancho)
    x0, x1 = max(0, corte.x), min(corte.ancho, corte.x + ancho)
    y0, y1 = max(0, corte.y), min(corte.alto, corte.y + alto)
    if x0 >= x1 or y0 >= y1:
        raise ErrorShowcase("La imagen quedó fuera del lienzo. Muévela o restablece los valores.")
    if (ancho, alto) == (clip.ancho, clip.alto) and (x0, y0, x1, y1) == (0, 0, corte.ancho, corte.alto):
        # Las piezas de exportación solo leen el lienzo. El encuadre es una
        # vista de los cuadros originales cuando no hay escalado ni márgenes.
        return Clip(clip.fotogramas[:, -corte.y:y1 - corte.y, -corte.x:x1 - corte.x], clip.fps)
    lienzo = np.zeros((clip.cantidad, corte.alto, corte.ancho, 4), np.uint8)
    for destino, fotograma in zip(lienzo, clip.fotogramas):
        imagen = escalar(fotograma, ancho, alto)
        destino[y0:y1, x0:x1] = imagen[y0 - corte.y:y1 - corte.y, x0 - corte.x:x1 - corte.x]
    return Clip(lienzo, clip.fps)


def dividir(lienzo: Clip, corte: Corte) -> list[Clip]:
    return [Clip(lienzo.fotogramas[:, :, a:b], lienzo.fps) for a, b in corte.tramos]


def crear_tira_alta(ruta: Path) -> Path:
    """Copia el GIF con el último byte cambiado de 3B a 21. El original no se toca."""
    datos = Path(ruta).read_bytes()
    if datos[-1:] != b"\x3b":
        raise ErrorShowcase(f"{ruta} no termina en 3B, así que no se creó su versión de tira alta.")
    destino = Path(ruta).parent / "tira_alta" / Path(ruta).name
    destino.parent.mkdir(exist_ok=True)
    destino.write_bytes(datos[:-1] + b"\x21")
    return destino


def dividir_y_exportar(clip: Clip, corte: Corte, carpeta, nombre: str, config: Config, *,
                       prioridad=None, ojos=(), ajustar=False, mp4=False, tira_alta=False,
                       originales=(), progreso=_nada, cancelado=None, otros_fps=None,
                       permitir_menos=False) -> Informe:
    """`prioridad` es una zona (x, y, ancho, alto) del lienzo cuyos colores se protegen.

    `ojos` son zonas iguales que encontró el programa: si alguna queda fuera, se ignora.
    `otros_fps` devuelve el mismo clip a otra velocidad. Sin eso, se reparten sus fotogramas.
    """
    progreso(0.02, "Encuadrando")
    corte = llenar(corte, (clip.ancho, clip.alto))
    lienzo = componer(clip, corte)
    zona = np.zeros((corte.alto, corte.ancho), bool)
    for x, y, ancho, alto in (*([prioridad] if prioridad else []), *ojos):
        zona[max(0, y):max(0, y + alto), max(0, x):max(0, x + ancho)] = True
        if prioridad and not zona.any():
            raise ErrorShowcase("La zona de colores prioritarios queda fuera de la pieza "
                                f"({corte.ancho}x{corte.alto}).")
    zonas = [zona[:, a:b] for a, b in corte.tramos] if zona.any() else None
    versiones = otros_fps and (lambda fps: dividir(componer(otros_fps(fps), corte), corte))
    informe = exportar(dividir(lienzo, corte), corte.expositor, carpeta, nombre, config,
                       ajustar=ajustar, mp4=lienzo if mp4 else None, zonas=zonas,
                       originales=originales, progreso=progreso, cancelado=cancelado,
                       permitir_menos=permitir_menos, versiones=versiones)
    if tira_alta and clip.animado:
        gifs = [r for r in informe.rutas if r.suffix == ".gif"]
        informe.rutas += [crear_tira_alta(r) for r in gifs]
    return informe
