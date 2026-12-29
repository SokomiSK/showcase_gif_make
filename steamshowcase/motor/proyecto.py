"""Proyectos guardados: un JSON con todos los ajustes, sin copiar los archivos originales."""
import base64
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .dividir import Corte, dividir_y_exportar, llenar
from .errores import Cancelado, ErrorShowcase
from .exportar import Informe, _nada
from .medios import MEMORIA_MAXIMA, Clip, alto_proporcional, cargar, leer_imagen
from .parpadeo import Ojo
from .respirar import (CAPAS_INICIALES, GIRO, Animador, General,
                       Movimiento)
from .zonas import CARA, ancho_de_cara

VERSION = 3
# Las únicas zonas que usa el programa: la figura, la cara y las de cada capa.
CLAVES = ("personaje", CARA, *(c.clave for c in CAPAS_INICIALES))
RAIZ = Path(__file__).resolve().parents[2]
CARPETA_ZONAS, CARPETA_PREAJUSTES = RAIZ / "zonas", RAIZ / "preajustes"


@dataclass(frozen=True, eq=False)
class AjustesRespirar:
    """Se compara por identidad: contiene máscaras y cada cambio crea un objeto nuevo."""
    movimiento: Movimiento = Movimiento()
    zonas: dict[str, np.ndarray] = field(default_factory=dict)  # incluye "personaje"
    ojos: tuple[Ojo, Ojo] = (Ojo(), Ojo())

    def animador(self, imagen: np.ndarray, ancho: int, alto: int | None = None) -> Animador:
        zonas = dict(self.zonas)
        return Animador(imagen, zonas.pop("personaje"), zonas, self.ojos, ancho, self.movimiento.capas, alto)

    def animacion_final(self, imagen: np.ndarray, ancho: int, fps: int, progreso=_nada, cancelado=None) -> Clip:
        """Dibuja un único clip al tamaño final."""
        return self.versiones(imagen, ancho, progreso, cancelado)(fps)

    def versiones(self, imagen: np.ndarray, ancho: int, progreso=_nada, cancelado=None):
        """Reutiliza el fondo y los campos de movimiento entre los FPS de una exportación."""
        proporcion = imagen.shape[0] / imagen.shape[1]
        preparado = None

        def generar(fps: int) -> Clip:
            nonlocal preparado
            if cancelado is not None and cancelado.is_set():
                raise Cancelado()
            m = replace(self.movimiento, fps=fps)
            # El límite de memoria puede cambiar el tamaño efectivo al bajar los FPS.
            limite = int((MEMORIA_MAXIMA * 0.6 / (4 * m.cantidad * proporcion)) ** 0.5)
            w = max(1, min(ancho, limite, 1200))
            h = alto_proporcional(imagen.shape[1], imagen.shape[0], w)
            if preparado is None or (preparado.ancho, preparado.alto) != (2 * w, 2 * h):
                preparado = None
                progreso(0.01, "Preparando")
                preparado = self.animador(imagen, 2 * w, 2 * h)
            # Cada velocidad se dibuja en sus instantes exactos para evitar tirones.
            return preparado.animar(m, progreso, cancelado, mitad=True)

        generar.ajustes = self  # con qué se dibuja: quien exporta puede reconocer si cambió
        return generar

    @property
    def recuadros_ojos(self) -> tuple:
        """(x, y, ancho, alto) de cada ojo, como fracción de la imagen."""
        cajas = []
        for ojo in self.ojos:
            if ojo.completo:
                p = np.array(ojo.abierto + ojo.cerrado)
                margen = 0.1 * np.ptp(p, axis=0)
                cajas.append((*(p.min(0) - margen), *(np.ptp(p, axis=0) + 2 * margen)))
        return tuple(tuple(float(v) for v in caja) for caja in cajas)


@dataclass(frozen=True)
class AjustesDividir:
    expositor: str
    alto: int
    separacion: int
    escala: float = 1.0
    x: int = 0
    y: int = 0
    fps: int | None = None  # None: se elige según el original
    zona: tuple | None = None  # colores prioritarios, como fracción de la imagen
    mp4: bool = False
    tira_alta: bool = False

    def corte(self, config: Config) -> Corte:
        return Corte(config.expositores[self.expositor], self.alto, self.separacion,
                     self.escala, self.x, self.y)

    def en_lienzo(self, zona, config: Config, medidas: tuple[int, int]):
        """Pasa una zona de fracciones de la imagen a píxeles del lienzo."""
        corte = llenar(self.corte(config), medidas)
        ancho = corte.ancho_imagen
        alto = alto_proporcional(*medidas, ancho)
        x, y, w, h = zona
        return (corte.x + round(x * ancho), corte.y + round(y * alto),
                max(1, round(w * ancho)), max(1, round(h * alto)))


@dataclass
class Proyecto:
    imagen: Path | None = None  # la que respira
    respirar: AjustesRespirar | None = None
    archivo: Path | None = None  # el que se divide; None si viene de la respiración
    dividir: AjustesDividir | None = None


def encuadre_inicial(config: Config, clave: str, medidas: tuple[int, int]) -> AjustesDividir:
    """Encuadre que muestra la imagen entera, sin zoom."""
    expositor = config.expositores[clave]
    ancho = Corte(expositor, 1, expositor.separacion).ancho
    return AjustesDividir(clave, min(4000, alto_proporcional(*medidas, ancho)), expositor.separacion)


# --- Guardar y abrir ---

def _mascara_a_texto(mascara: np.ndarray) -> str:
    # Una máscara de dos tonos en PNG ocupa pocos KB, así que cabe dentro del JSON.
    return base64.b64encode(cv2.imencode(".png", mascara)[1].tobytes()).decode("ascii")


def _texto_a_mascara(texto: str) -> np.ndarray:
    mascara = cv2.imdecode(np.frombuffer(base64.b64decode(texto), np.uint8), cv2.IMREAD_GRAYSCALE)
    if mascara is None:
        raise ValueError("máscara dañada")
    return mascara


def _escribir(datos: dict, ruta: Path) -> None:
    temporal = ruta.with_name(ruta.name + ".tmp")
    try:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        # Se escribe aparte y se reemplaza al final: un corte no arruina el archivo anterior.
        temporal.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporal, ruta)
    except OSError as error:
        temporal.unlink(missing_ok=True)
        raise ErrorShowcase(f"No se pudo guardar en {ruta}: {error}") from error


def guardar_proyecto(proyecto: Proyecto, ruta) -> None:
    datos = {"version": VERSION}
    if proyecto.respirar:
        r = proyecto.respirar
        datos["respirar"] = {
            "imagen": str(proyecto.imagen.resolve()), "movimiento": asdict(r.movimiento),
            "ojos": [asdict(o) for o in r.ojos],
            "zonas": {n: _mascara_a_texto(m) for n, m in r.zonas.items()}}
    if proyecto.dividir:
        archivo = str(proyecto.archivo.resolve()) if proyecto.archivo else None
        datos["dividir"] = {"archivo": archivo, **asdict(proyecto.dividir)}
    _escribir(datos, Path(ruta))


def _conocidos(clase, datos: dict) -> dict:
    """Ignora campos que esta versión no conoce; los que falten usan su valor inicial."""
    nombres = {f.name for f in fields(clase)}
    return {k: v for k, v in datos.items() if k in nombres}


def _con_valores(capas, datos) -> tuple:
    """Las capas del programa con la fuerza y el retraso guardados. Las que falten quedan igual."""
    guardadas = {(d["clave"], d["tipo"]): d for d in datos}
    nuevas = tuple(replace(c, **{k: float(d[k]) for k in DE_PREAJUSTE}) if (d := guardadas.get((c.clave, c.tipo))) else c
                   for c in capas)
    if not all(0 <= c.fuerza <= 1000 for c in nuevas):
        raise ValueError("fuerza fuera de rango")
    return nuevas


def _a_porcentaje(capas, zonas) -> tuple:
    """Hasta la versión 2, la fuerza iba en píxeles para una imagen de 850 px de alto."""
    a, _ = ancho_de_cara(zonas.get(CARA), zonas["personaje"])
    factor = 100 * len(zonas["personaje"]) / 850 / a
    return tuple(c if c.tipo == GIRO else replace(c, fuerza=round(c.fuerza * factor, 1)) for c in capas)


def _actualizar(movimiento: dict) -> None:
    """La versión 1 guardaba torso, piernas y cabeza aparte de las demás capas."""
    antiguas = [asdict(replace(c, fuerza=movimiento[c.clave],
                               retraso=movimiento["retraso_cabeza"] if c.clave == "cabeza" else 0.0))
                for c in CAPAS_INICIALES[:3]]
    movimiento["capas"] = [*antiguas, *movimiento["capas"]]


def _leer_general(datos: dict) -> General:
    general = General(**{k: float(v) for k, v in _conocidos(General, datos).items()})
    if not all(0 <= v <= 2 for v in asdict(general).values()):
        raise ValueError("controles generales no válidos")
    return general


def _leer_ojos(datos) -> tuple[Ojo, ...]:
    # Los proyectos anteriores no traen tonos ni grosor: quedan con un solo color y la línea de siempre.
    ojos = tuple(Ojo(tuple(map(tuple, o["abierto"])), tuple(map(tuple, o["cerrado"])),
                     tuple(map(int, o["piel"])) if o.get("piel") else None,
                     tuple((float(x), float(y), *map(int, color)) for x, y, *color in o.get("tonos", ())),
                     float(o.get("trazo", 1))) for o in datos)
    for o in ojos:
        if not 0.2 <= o.trazo <= 3 or any(len(t) != 5 or not all(-1 <= v <= 2 for v in t[:2])
                                          or not all(0 <= v <= 255 for v in t[2:]) for t in o.tonos):
            raise ValueError("color o línea de los ojos fuera de rango")
    return ojos


def _buscar(texto: str, proyecto: Path) -> Path:
    """Si el archivo ya no está en su lugar, prueba al lado del proyecto."""
    ruta = Path(texto)
    vecino = proyecto.parent / ruta.name
    return vecino if not ruta.is_file() and vecino.is_file() else ruta


def abrir_proyecto(ruta, config: Config) -> Proyecto:
    """No comprueba que existan los originales: quien llama decide qué hacer si faltan."""
    ruta = Path(ruta)
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8-sig"))
        if datos["version"] > VERSION:
            raise ErrorShowcase("El proyecto se guardó con una versión más nueva del programa.")
        proyecto = Proyecto()
        if r := datos.get("respirar"):
            if datos["version"] == 1:
                _actualizar(r["movimiento"])
            r["movimiento"].setdefault("capas", [asdict(c) for c in CAPAS_INICIALES])
            # Abrirlo sin sus otras zonas y guardarlo encima las perdería: mejor avisar.
            if r["zonas"].keys() - set(CLAVES):
                raise ErrorShowcase("Este proyecto tiene capas que esta versión del programa no usa. No se modificó.")
            r["movimiento"]["general"] = _leer_general(r["movimiento"].get("general", {}))
            movimiento = Movimiento(**_conocidos(Movimiento, r["movimiento"]))
            movimiento = replace(movimiento, capas=_con_valores(CAPAS_INICIALES, movimiento.capas))
            zonas = {n: _texto_a_mascara(t) for n, t in r["zonas"].items()}
            ojos = _leer_ojos(r["ojos"])
            if "personaje" not in zonas or len(ojos) != 2 or not 0 < movimiento.duracion <= 60 \
                    or movimiento.fps not in config.fps_permitidos:
                raise ValueError("ajustes de respiración no válidos")
            if datos["version"] < 3:
                movimiento = replace(movimiento, capas=_a_porcentaje(movimiento.capas, zonas))
            proyecto.imagen = _buscar(r["imagen"], ruta)
            proyecto.respirar = AjustesRespirar(movimiento, zonas, ojos)
        if d := datos.get("dividir"):
            ajustes = AjustesDividir(**_conocidos(AjustesDividir, d))
            ajustes = replace(ajustes, zona=tuple(ajustes.zona) if ajustes.zona else None)
            if ajustes.expositor not in config.expositores or ajustes.alto < 1 or ajustes.escala <= 0 \
                    or ajustes.separacion < 0 or ajustes.fps not in (None, *config.fps_permitidos):
                raise ValueError("ajustes de corte no válidos")
            proyecto.archivo = _buscar(d["archivo"], ruta) if d["archivo"] else None
            proyecto.dividir = ajustes
            if not proyecto.archivo and not proyecto.respirar:
                raise ValueError("falta el archivo de origen")
    except OSError as error:
        raise ErrorShowcase(f"No se pudo abrir el proyecto {ruta}: {error}") from error
    except (ValueError, KeyError, TypeError, AttributeError, cv2.error) as error:
        raise ErrorShowcase(f"El proyecto {ruta} está dañado o no es válido: {error}") from error
    if not proyecto.respirar and not proyecto.dividir:
        raise ErrorShowcase(f"El proyecto {ruta} está vacío.")
    return proyecto


# --- Preajustes: cómo se mueve. Sirven con cualquier imagen ---

# Lo que se guarda de cada capa y se comparte entre imágenes.
DE_PREAJUSTE = ("fuerza", "retraso")


def guardar_preajuste(m: Movimiento, ruta) -> None:
    capas = [{k: getattr(c, k) for k in ("clave", "tipo", *DE_PREAJUSTE)} for c in m.capas]
    _escribir({"preajuste": 1, "duracion": m.duracion, "fps": m.fps, "parpadeo_dura": m.parpadeo_dura,
               "parpadeo_momento": m.parpadeo_momento, "natural": m.natural,
               "general": asdict(m.general), "capas": capas}, Path(ruta))


def aplicar_preajuste(ruta, m: Movimiento, config: Config) -> Movimiento:
    """Aplica el ritmo sin reemplazar las zonas ya pintadas."""
    try:
        datos = json.loads(Path(ruta).read_text(encoding="utf-8-sig"))
        if datos.get("preajuste") != 1:
            raise ValueError("no es un preajuste")
        nuevo = replace(m, duracion=float(datos["duracion"]), fps=datos["fps"], capas=_con_valores(m.capas, datos["capas"]),
                        natural=bool(datos.get("natural", False)),
                        parpadeo_dura=float(datos["parpadeo_dura"]), general=_leer_general(datos["general"]))
        if not 0 < nuevo.duracion <= 60 or nuevo.fps not in config.fps_permitidos:
            raise ValueError("valores fuera de rango")
        momento = float(datos.get("parpadeo_momento", m.parpadeo_momento))
        return replace(nuevo, parpadeo_momento=max(0, min(momento, nuevo.duracion)))
    except OSError as error:
        raise ErrorShowcase(f"No se pudo abrir el preajuste {ruta}: {error}") from error
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ErrorShowcase(f"El preajuste {ruta} no es válido: {error}") from error


# --- Zonas corregidas: pertenecen a una sola imagen ---

def _archivo_de_zonas(imagen: Path) -> Path:
    # Se reconoce por su contenido, así siguen sirviendo si se mueve o se renombra.
    return CARPETA_ZONAS / f"{hashlib.sha256(Path(imagen).read_bytes()).hexdigest()[:24]}.json"


def guardar_zonas(estado: AjustesRespirar, imagen) -> None:
    _escribir({"zonas_de": Path(imagen).name, "ojos": [asdict(o) for o in estado.ojos],
               "zonas": {n: _mascara_a_texto(z) for n, z in estado.zonas.items()}}, _archivo_de_zonas(imagen))


def leer_zonas(imagen) -> AjustesRespirar | None:
    """Zonas corregidas antes para esta misma imagen, con los movimientos iniciales."""
    ruta = _archivo_de_zonas(imagen)
    if not ruta.is_file():
        return None
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        zonas = {n: _texto_a_mascara(t) for n, t in datos["zonas"].items() if n in CLAVES}
        ojos = _leer_ojos(datos["ojos"])
        return AjustesRespirar(Movimiento(parpadeo=any(o.completo for o in ojos)), zonas, ojos) \
            if "personaje" in zonas and len(ojos) == 2 else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, cv2.error):
        return None  # un archivo dañado no impide abrir la imagen: se vuelven a proponer


# --- Exportar ---

def exportar_proyecto(proyecto: Proyecto, carpeta, config: Config, *, ajustar=False, mp4=False,
                      progreso=_nada, cancelado=None, **opciones) -> Informe:
    """Hace sin ventana lo mismo que «Enviar a Dividir» y «Exportar»."""
    ajustes = proyecto.dividir
    if proyecto.archivo:
        corte = ajustes.corte(config)
        clip = cargar(proyecto.archivo, config.fps_permitidos, corte.ancho_imagen, ajustes.fps, cancelado)
        origen, nombre = proyecto.archivo, proyecto.archivo.stem
    else:
        origen, nombre = proyecto.imagen, f"{proyecto.imagen.stem}_respira"
        if not origen.is_file():
            raise ErrorShowcase(f"No existe el archivo: {origen}")
        r, imagen = proyecto.respirar, leer_imagen(origen)
        ajustes = ajustes or encuadre_inicial(config, "destacada", imagen.shape[1::-1])
        ancho = llenar(ajustes.corte(config), imagen.shape[1::-1]).ancho_imagen

        fps = ajustes.fps or r.movimiento.fps
        if ajustar:
            otros_fps = r.versiones(imagen, ancho, progreso, cancelado)
            clip = otros_fps(fps)
            opciones["otros_fps"] = otros_fps
        else:
            # Sin reintentos se pueden soltar los campos antes de codificar.
            clip = r.animacion_final(imagen, ancho, fps, progreso, cancelado)
        opciones["ojos"] = r.recuadros_ojos
    return exportar_ajustes(clip, ajustes, (clip.ancho, clip.alto), carpeta, nombre, config,
                            ajustar=ajustar, mp4=mp4, originales=[origen],
                            progreso=progreso, cancelado=cancelado, **opciones)


def exportar_ajustes(clip, ajustes: AjustesDividir, medidas, carpeta, nombre: str, config: Config, *,
                     mp4=False, ojos=(), **opciones) -> Informe:
    """Punto común de la ventana y de la línea de comandos."""
    zona = ajustes.en_lienzo(ajustes.zona, config, medidas) if ajustes.zona else None
    return dividir_y_exportar(
        clip, ajustes.corte(config), carpeta, f"{nombre}_{ajustes.expositor}", config,
        prioridad=zona, ojos=[ajustes.en_lienzo(o, config, medidas) for o in ojos], mp4=mp4 or ajustes.mp4,
        tira_alta=ajustes.tira_alta, **opciones)
