"""Exporta GIF, PNG y MP4, y ajusta los GIF al peso permitido."""
import math
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from . import ffmpeg
from .config import BYTES_POR_MB, Config, Expositor
from .equipo import hilos_del_equipo
from .errores import Cancelado, ErrorShowcase, NecesitaPermiso
from .inspeccion import Info, inspeccionar
from .medios import Clip
from .paleta import Paletas
from .validar import validar

# Tramado ordenado: su dibujo no cambia de un fotograma a otro, así que lo quieto queda
# igual y no pesa. Con sierra2_4a o floyd_steinberg el ruido se mueve en cada fotograma.
TRAMADO = "dither=bayer:bayer_scale=3:diff_mode=rectangle"

# «Ajustar al límite» prueba en este orden. Más abajo de esto solo se sigue con permiso.
FPS_AJUSTE = (25, 20)
COLORES_AJUSTE = (192, 128)
COLORES_CON_PERMISO = (96, 64)
# Otra salida, también con permiso: guardar menos cambios de color. Con esto pueden entrar 20 FPS
# donde habría que bajar a 10. Es la diferencia, de 0 a 255, que puede quedar sin actualizar.
TOLERANCIAS = (8, 14)
ULTIMO_RECURSO = ((10, 128), (10, 64), (10, 32))  # (FPS, colores)


@dataclass(frozen=True)
class Ajustes:
    fps: int
    colores: int = 256
    tolerancia: int = 0  # cuánto puede cambiar un color sin que se guarde de nuevo
    grano: bool = True  # sin él, el dibujo se alisa apenas: el grano se mueve con el personaje y pesa


@dataclass(frozen=True)
class Opcion:
    """Una salida que entra en el peso a cambio de calidad. Los archivos existen mientras se elige."""
    ajustes: Ajustes
    rutas: list[Path]
    peso: int  # de la pieza más pesada, en bytes


@dataclass
class Informe:
    piezas: list[Info]
    problemas: list[str]
    cambios: list[str] = field(default_factory=list)
    rutas: list[Path] = field(default_factory=list)  # vacía si no se guardó nada
    ajustes: Ajustes | None = None  # FPS y colores del GIF. None si es una imagen fija


def _nada(fraccion: float, texto: str) -> None:
    """Progreso por defecto: no informa."""


def remuestrear(clip: Clip, fps: int) -> Clip:
    """Cambia los FPS repartiendo los fotogramas a lo largo de todo el bucle."""
    if fps == clip.fps:
        return clip
    cantidad = max(1, round(clip.cantidad * fps / clip.fps))
    return Clip(clip.fotogramas[np.arange(cantidad) * clip.cantidad // cantidad], fps)


def _bytes(fotogramas: np.ndarray) -> memoryview:
    return memoryview(np.ascontiguousarray(fotogramas)).cast("B")


def guardar_png(imagen: np.ndarray, destino: Path) -> None:
    correcto, datos = cv2.imencode(".png", cv2.cvtColor(imagen, cv2.COLOR_RGBA2BGRA),
                                   [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not correcto:
        raise ErrorShowcase("No se pudo crear el PNG.")
    Path(destino).write_bytes(datos.tobytes())


def aplanar(fotogramas: np.ndarray) -> np.ndarray:
    """Fotogramas RGB opacos. Lo transparente queda sobre negro.

    Con transparencia, el GIF tiene que borrar y redibujar cada fotograma completo.
    """
    salida = np.empty((*fotogramas.shape[:3], 3), np.uint8)
    for f, destino in zip(fotogramas, salida):
        # En dibujos de fondo opaco solo unos pocos bordes suavizados
        # pueden tener alfa. FFmpeg necesita el RGB contiguo en ambos casos.
        alfa = cv2.extractChannel(f, 3)
        parcial = alfa != 255
        cantidad = np.count_nonzero(parcial)
        if cantidad < alfa.size // 10:
            cv2.cvtColor(f, cv2.COLOR_RGBA2RGB, dst=destino)
            if cantidad:
                y, x = np.nonzero(parcial)
                destino[y, x] = np.multiply(destino[y, x], alfa[y, x, None], dtype=np.uint16) // 255
            continue
        color = np.multiply(f[..., :3], f[..., 3:], dtype=np.uint16)
        np.floor_divide(color, 255, out=destino, casting="unsafe")
    return salida


def asentar(fotogramas: np.ndarray, tolerancia: int) -> np.ndarray:
    """Copia donde cada píxel conserva su color hasta que cambia más que `tolerancia`.

    Se compara con lo que ya se muestra, no con el fotograma anterior: así la diferencia no se acumula.
    """
    salida = fotogramas.copy()
    for antes, ahora in zip(salida, salida[1:]):
        cambio = cv2.absdiff(ahora, antes).max(2) > tolerancia
        cv2.copyTo(antes, (~cambio).view(np.uint8), ahora)
    return salida


def alisar(fotogramas: np.ndarray) -> np.ndarray:
    """Copia sin el grano fino. Las líneas del dibujo quedan, porque cambian mucho más que el grano."""
    salida = np.empty_like(fotogramas)
    for antes, destino in zip(fotogramas, salida):
        destino[:] = cv2.bilateralFilter(antes, 5, 14, 1.6)
    return salida


def _guardar_gif(fotogramas: np.ndarray, fps: int, paleta: Path, destino: Path, cancelado) -> None:
    """Recibe fotogramas RGB opacos, así FFmpeg guarda solo lo que cambia."""
    alto, ancho = fotogramas.shape[1:3]
    ffmpeg.ejecutar("ffmpeg", [
        "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ancho}x{alto}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(paleta), "-lavfi", f"[0][1]paletteuse={TRAMADO}",
        "-fps_mode", "passthrough", "-loop", "0", "-f", "gif", str(destino),
    ], _bytes(fotogramas), cancelado)


def guardar_mp4(clip: Clip, destino: Path, cancelado=None) -> None:
    ffmpeg.ejecutar("ffmpeg", [
        "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{clip.ancho}x{clip.alto}",
        "-r", str(clip.fps), "-i", "pipe:0",
        # H.264 exige medidas pares.
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-threads", str(max(1, hilos_del_equipo() // 2)), "-crf", "16",
        "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-f", "mp4", str(destino),
    ], _bytes(aplanar(clip.fotogramas)), cancelado)


class _Codificador:
    """Prueba ajustes sobre todas las piezas a la vez, para que sigan iguales entre sí."""

    def __init__(self, piezas, zonas, carpeta: Path, cancelado, versiones=None):
        self.carpeta, self.cancelado, self.fps = carpeta, cancelado, piezas[0].fps
        self._versiones = versiones or (lambda fps: [remuestrear(p, fps) for p in piezas])
        self._fotogramas = {self.fps: [aplanar(p.fotogramas) for p in piezas]}
        # Una sola paleta para todo el clip y todas las piezas: con una por fotograma los
        # colores temblarían y nada quedaría igual al fotograma anterior.
        self._paletas = Paletas(self._fotogramas[self.fps], zonas)

    def codificar(self, ajustes: Ajustes) -> list[Path]:
        if ajustes.fps not in self._fotogramas:
            # Se guarda una sola velocidad a la vez, para no llenar la memoria.
            self._fotogramas.clear()
            self._fotogramas = {ajustes.fps: [aplanar(p.fotogramas) for p in self._versiones(ajustes.fps)]}
        paleta = self.carpeta / f"paleta_{ajustes.colores}.png"
        if not paleta.exists():
            guardar_png(self._paletas.crear(ajustes.colores), paleta)
        rutas = [self.carpeta / f"{ajustes.fps}_{ajustes.colores}_{ajustes.tolerancia}_{int(ajustes.grano)}_{n}.gif"
                 for n in range(len(self._fotogramas[ajustes.fps]))]
        for fotogramas, ruta in zip(self._fotogramas[ajustes.fps], rutas):
            if not ajustes.grano:
                fotogramas = alisar(fotogramas)
            if ajustes.tolerancia:
                fotogramas = asentar(fotogramas, ajustes.tolerancia)
            _guardar_gif(fotogramas, ajustes.fps, paleta, ruta, self.cancelado)
        return rutas


def _pasos(fps: int) -> tuple[list[Ajustes], list[Ajustes]]:
    """Qué probar para bajar el peso, en orden: lo normal y lo que necesita permiso."""
    normales = [Ajustes(fps), *(Ajustes(f) for f in FPS_AJUSTE if f < fps)]
    menor = normales[-1].fps
    normales += [Ajustes(menor, c) for c in COLORES_AJUSTE]
    extra = [Ajustes(menor, c) for c in COLORES_CON_PERMISO]
    extra += [Ajustes(f, c) for f, c in ULTIMO_RECURSO if f < menor or c < COLORES_CON_PERMISO[-1]]
    return normales, extra


def _crear_gifs(codificador: _Codificador, config, ajustar, elegir, progreso):
    """Devuelve las rutas y los ajustes usados: los primeros de la lista que entran en el peso."""
    normales, extra = _pasos(codificador.fps)
    if not ajustar:
        progreso(0.3, "Creando el GIF")
        return codificador.codificar(normales[0]), normales[0]
    suaves = [Ajustes(normales[-1].fps, tolerancia=t) for t in TOLERANCIAS]
    lisos = [Ajustes(normales[-1].fps, c, grano=False) for c in (256, COLORES_AJUSTE[-1])]
    hechos, total = 0, len(normales) + len(suaves) + len(lisos) + len(extra)

    def primera(pasos) -> tuple[Opcion | None, Opcion]:
        """La primera que entra en el peso, si hay alguna, y la última que se probó."""
        nonlocal hechos
        for ajustes in pasos:
            progreso(0.1 + 0.8 * hechos / total, f"Probando {ajustes.fps} FPS y {ajustes.colores} colores")
            hechos += 1
            rutas = codificador.codificar(ajustes)
            opcion = Opcion(ajustes, rutas, max(r.stat().st_size for r in rutas))
            if opcion.peso <= config.peso_objetivo:
                return opcion, opcion
        return None, opcion

    def detalle(o: Opcion) -> str:
        return (f"Con {o.ajustes.fps} FPS y {o.ajustes.colores} colores pesa {o.peso / BYTES_POR_MB:.1f} MB, "
                f"y el objetivo es {config.peso_objetivo / BYTES_POR_MB:g} MB.")

    entra, ultima = primera(normales)
    if entra:
        return entra.rutas, entra.ajustes
    if elegir is None:
        raise NecesitaPermiso(detalle(ultima))
    # Lo que sigue se nota: se prepara una salida de cada clase y decide la persona, viéndolas.
    liso, _ = primera(lisos)
    suave, _ = primera(suaves)
    menos, ultima = primera(extra)
    opciones = [o for o in (liso, suave, menos) if o]
    if not opciones:
        raise ErrorShowcase(f"{detalle(ultima)} Acorta la animación o reduce su altura "
                            f"cerca de un {math.ceil(100 * (1 - config.peso_objetivo / ultima.peso))} %.")
    progreso(0.9, "Esperando tu elección")
    elegida = elegir(opciones)
    if elegida is None:
        raise ErrorShowcase("No se guardó nada. Acorta la animación o reduce su altura.")
    return elegida.rutas, elegida.ajustes


def _describir(antes: int, despues: Ajustes) -> list[str]:
    cambios = []
    if antes != despues.fps:
        cambios.append(f"FPS: de {antes} a {despues.fps}")
    if despues.colores != 256:
        cambios.append(f"Colores: de 256 a {despues.colores}")
    if despues.tolerancia:
        cambios.append("Se omitieron los cambios de color muy leves entre cuadros")
    if not despues.grano:
        cambios.append("Se alisó el grano fino del dibujo")
    return cambios


def _destinos(carpeta: Path, nombre: str, cantidad: int, extension: str) -> list[Path]:
    if cantidad == 1:
        return [carpeta / f"{nombre}{extension}"]
    return [carpeta / f"{nombre}_{n}{extension}" for n in range(1, cantidad + 1)]


def exportar(piezas: list[Clip], expositor: Expositor, carpeta, nombre: str, config: Config,
             *, ajustar=False, mp4: Clip | None = None, zonas=None, originales=(),
             progreso=_nada, cancelado: Event | None = None, elegir=None,
             versiones=None) -> Informe:
    """Crea las piezas, las valida y solo las guarda si no hay problemas.

    `zonas` lleva una máscara booleana (o None) por pieza con los colores prioritarios.
    `mp4` es el clip completo que se guarda además como video, sin cortes.
    `originales` son los archivos de entrada, que nunca se sobrescriben.
    `elegir` recibe las opciones que bajan la calidad y devuelve una, o None para no guardar nada.
    Sin `elegir`, si hace falta bajarla se avisa con NecesitaPermiso.
    `versiones` devuelve las piezas a otros FPS. Sin eso, se reparten los fotogramas que hay.
    """
    carpeta = Path(carpeta)
    animado = any(p.animado for p in piezas)
    destinos = _destinos(carpeta, nombre, len(piezas), ".gif" if animado else ".png")
    videos = [carpeta / f"{nombre}.mp4"] if mp4 and animado else []
    protegidos = {Path(o).resolve() for o in originales}
    if any(d.resolve() in protegidos for d in destinos + videos):
        raise ErrorShowcase("La salida reemplazaría al archivo original. Elige otra carpeta u otro nombre.")

    # Se trabaja en una carpeta temporal para no dejar archivos a medias.
    with tempfile.TemporaryDirectory(prefix="steamshowcase_") as temporal:
        temporal = Path(temporal)
        cambios, ajustes = [], None
        if animado:
            codificador = _Codificador(piezas, zonas, temporal, cancelado, versiones)
            rutas, ajustes = _crear_gifs(codificador, config, ajustar, elegir, progreso)
            cambios = _describir(piezas[0].fps, ajustes)
        else:
            rutas = _destinos(temporal, "fija", len(piezas), ".png")
            for pieza, ruta in zip(piezas, rutas):
                guardar_png(pieza.fotogramas[0], ruta)

        infos = [inspeccionar(r) for r in rutas]
        informe = Informe(infos, validar(infos, expositor, config), cambios, ajustes=ajustes)
        if informe.problemas:
            return informe

        listos = list(zip(rutas, destinos))
        if videos:
            progreso(0.92, "Creando el MP4")
            guardar_mp4(mp4, temporal / "video.mp4", cancelado)
            listos.append((temporal / "video.mp4", videos[0]))

        if cancelado is not None and cancelado.is_set():
            raise Cancelado()
        try:
            carpeta.mkdir(parents=True, exist_ok=True)
            for ruta, destino in listos:
                shutil.copyfile(ruta, destino)
        except OSError as error:
            raise ErrorShowcase(f"No se pudo guardar en {carpeta}: {error}") from error
        informe.rutas = [d for _, d in listos]
    progreso(1.0, "Listo")
    return informe
