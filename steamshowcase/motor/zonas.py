"""Propone las zonas de una ilustración a partir de la cara. Después se corrigen a mano.

Todas las medidas van en anchos de cara (A), para que sirvan con cualquier tamaño y encuadre.
"""
import cv2
import numpy as np

from .caras import Cara
from .mascara import completar_figura, es_piel, familia_de_color, figura_exacta, proponer_personaje

CARA = "cara"
PROPONIBLES = ("personaje", CARA, "cabeza", "torso", "piernas", "pelo", "mechones")
MARGEN_CARA = 0.1  # lo que se agranda el recuadro, para incluir orejas y flequillo


def ancho_de_cara(cara: np.ndarray | None, figura: np.ndarray) -> tuple[float, bool]:
    """A en píxeles y si es una estimación, porque no hay una cara marcada."""
    if cara is not None and cara.any():
        return max(4.0, np.ptp(np.flatnonzero(cara.any(0))) / (1 + 2 * MARGEN_CARA)), False
    # En un cuerpo o un busto dibujado, la cara ronda este tamaño respecto de la silueta.
    return max(4.0, 0.22 * float(np.sqrt((figura > 0).sum()))), True


def cara_de_zona(zona: np.ndarray) -> Cara:
    """El recuadro de una cara ya marcada, sin el margen con que se dibuja su zona."""
    alto, ancho = zona.shape
    x, y, w, h = cv2.boundingRect(zona)
    sobra = MARGEN_CARA / (1 + 2 * MARGEN_CARA)
    return Cara((x + sobra * w) / ancho, (y + sobra * h) / alto,
                w * (1 - 2 * sobra) / ancho, h * (1 - 2 * sobra) / alto)


def proponer(imagen: np.ndarray, c: Cara | None = None, figura=None) -> dict[str, np.ndarray]:
    """Zonas a partir de la cara. `figura` es la silueta, si ya se conoce."""
    if c is None:
        # Sin una cara que ubique las partes, respira la figura entera.
        figura = proponer_personaje(imagen) if figura is None else figura
        return {"personaje": figura, "torso": figura.copy()} if figura.any() else {"personaje": figura}
    alto, ancho = imagen.shape[:2]
    if figura is None:
        figura = figura_exacta(imagen)
    if figura is None:
        figura = proponer_personaje(imagen, c) > 0
        pelo = _todo_el_pelo(imagen[..., :3], np.ones_like(figura), c)
        figura = completar_figura(imagen[..., :3], figura, pelo, c.ancho * ancho)
    figura = figura > 0
    if not figura.any():
        return {"personaje": np.zeros((alto, ancho), np.uint8)}
    pelo = _todo_el_pelo(imagen[..., :3], figura, c)
    a, x, y, h = c.ancho * ancho, c.x * ancho, c.y * alto, c.alto * alto
    centro, menton = x + a / 2, y + h
    fila, columna = np.ogrid[:alto, :ancho]
    # Un cuadrado de esquinas redondas abarca orejas y flequillo mejor que un óvalo.
    r = 0.5 + MARGEN_CARA
    cara = figura & ((np.abs((columna - centro) / (a * r)) ** 4 + np.abs((fila - y - h / 2) / (h * r)) ** 4) <= 1)
    zonas = {"personaje": figura, CARA: cara,
             "cabeza": figura & (fila < menton) & (np.abs(columna - centro) < 1.3 * a) & (fila > y - 1.6 * h)}
    zonas["cabeza"] = _junto_a(zonas["cabeza"], cara) | cara
    abajo = np.flatnonzero(figura.any(1))[-1]
    cerca = np.abs(columna - centro) < 2.5 * a
    zonas["torso"] = figura & cerca & (fila >= menton) & (fila < menton + 2.6 * a)
    # Solo hay piernas si el cuerpo termina antes del borde y es bastante más largo que un busto.
    if abajo > menton + 4 * a and abajo < alto - 0.05 * a:
        zonas["piernas"] = figura & (fila >= menton + 3 * a)
    # En un primer plano solo se mueven la cabeza y los hombros.
    if alto - menton > 0.6 * a:
        zonas["pelo"], zonas["mechones"] = _pelo_suelto(pelo, cara, centro, menton, a)
    return {n: np.where(z, 255, 0).astype(np.uint8) for n, z in zonas.items() if n in ("personaje", CARA) or z.any()}


def corregir(imagen: np.ndarray, zonas: dict, figura: np.ndarray) -> dict:
    """Cambia la figura y reparte lo que se agregó entre las zonas, para que también se mueva."""
    nuevo = (figura > 0) & (zonas["personaje"] == 0)
    cara = cara_de_zona(zonas[CARA]) if CARA in zonas and zonas[CARA].any() else None
    propuesta = proponer(imagen, cara, figura) if nuevo.any() else {}
    vacia = np.zeros_like(figura)
    salida = {}
    for clave in {**zonas, **propuesta}:
        zona = cv2.bitwise_and(zonas.get(clave, vacia), figura)
        zona[nuevo] = propuesta.get(clave, vacia)[nuevo]
        salida[clave] = zona
    return {**salida, "personaje": figura}


def _junto_a(zona: np.ndarray, semilla: np.ndarray) -> np.ndarray:
    """Las manchas de `zona` que tocan la semilla."""
    _, etiquetas = cv2.connectedComponents(zona.astype(np.uint8))
    return zona & np.isin(etiquetas, np.unique(etiquetas[semilla & zona]))


def _todo_el_pelo(rgb: np.ndarray, figura: np.ndarray, c: Cara) -> np.ndarray:
    """Pelo del personaje según su color.

    Solo se busca dentro de `figura`: afuera, un fondo del mismo color se colaría y se movería.
    """
    alto, ancho = figura.shape
    a, x, y, h = c.ancho * ancho, c.x * ancho, c.y * alto, c.alto * alto
    fila, columna = np.ogrid[:alto, :ancho]
    lado = np.abs(columna - x - a / 2)
    # Sobre la frente casi todo es pelo: de ahí sale su color.
    muestra = figura & (fila < y + 0.25 * h) & (fila > y - 0.35 * h) & (lado < 0.45 * a) & ~es_piel(rgb)
    if muestra.sum() < 0.05 * a * a:
        return np.zeros_like(figura)
    cerca = figura & (lado < 1.9 * a) & (fila > y - 0.9 * h) & (fila < y + h + 5 * a)
    n = 2 * max(1, round(0.015 * a)) + 1
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    pelo = familia_de_color(rgb, muestra, cerca).astype(np.uint8)
    pelo = cv2.morphologyEx(cv2.morphologyEx(pelo, cv2.MORPH_OPEN, nucleo), cv2.MORPH_CLOSE, nucleo) > 0
    return _junto_a(pelo & cerca, muestra & pelo)


def _pelo_suelto(pelo, cara, centro: float, menton: float, a: float):
    """Pelo que cuelga por debajo del mentón: (largo, mechones delanteros).

    Con pelo corto o recogido no hay nada que cuelgue y las dos zonas quedan vacías.
    """
    fila, columna = np.ogrid[:pelo.shape[0], :pelo.shape[1]]
    suelto = pelo & ~cara & (fila > menton - 0.4 * a)
    largo = np.zeros_like(pelo)
    cantidad, etiquetas, datos, _ = cv2.connectedComponentsWithStats(suelto.astype(np.uint8))
    for i in range(1, cantidad):
        arriba, alto, area = (datos[i, k] for k in (cv2.CC_STAT_TOP, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
        # Tiene que pasar claramente del mentón, y nacer cerca de la cabeza.
        if area > 0.04 * a * a and arriba + alto > menton + 0.4 * a and arriba < menton + 0.3 * a:
            largo |= etiquetas == i
    delante = largo & (np.abs(columna - centro) < 0.55 * a)
    return largo & ~delante, delante
