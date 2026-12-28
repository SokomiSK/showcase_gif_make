"""Ubica la cara y los ojos a partir de tres líneas que traza la persona, sin nada externo.

Dos líneas encierran los ojos, una por arriba y otra por debajo, y la tercera va de la frente al
mentón. Con eso se sabe dónde está la cara, cuánto mide, cuánto se inclina y a qué altura hay ojos.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .errores import ErrorShowcase
from .parpadeo import PUNTOS_CURVA, Ojo, curva, en_puntos, linea_cerrada

LADO = 240  # la cara se endereza y se mira en un cuadro de este tamaño
LINEA = LADO / 1.5  # lo que miden ahí las líneas de los ojos
LARGO_MINIMO = 12  # píxeles: menos que esto es un clic o un temblor, no una línea


@dataclass(frozen=True)
class Cara:
    """Recuadro de la cara y sus ojos, como fracción de la imagen."""
    x: float
    y: float
    ancho: float
    alto: float
    ojos: tuple[Ojo, ...] = ()


def _en(linea, x):
    """Altura de una línea en la columna `x`, también más allá de sus puntas."""
    (x0, y0), (x1, y1) = linea
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _ordenar(lineas) -> tuple:
    """Devuelve (arriba, abajo, vertical), de izquierda a derecha y de arriba a abajo.

    Se reconocen por su forma, así que da igual en qué orden y hacia qué lado se tracen.
    """
    lineas = [np.array(l, float) for l in lineas]
    largos = [np.linalg.norm(l[1] - l[0]) for l in lineas]
    if len(lineas) != 3 or min(largos) < LARGO_MINIMO:
        raise ErrorShowcase("Alguna línea quedó muy corta. Tienen que ir de lado a lado de la cara.")
    # Las dos de los ojos son las más paralelas entre sí. La que queda es la de la frente al mentón.
    rumbos = [(l[1] - l[0]) / n for l, n in zip(lineas, largos)]
    v = max(range(3), key=lambda i: abs(rumbos[i - 1] @ rumbos[i - 2]))
    vertical = lineas[v]
    ojos = [l if l[0][0] < l[1][0] else l[::-1] for i, l in enumerate(lineas) if i != v]
    vertical = vertical if vertical[0][1] < vertical[1][1] else vertical[::-1]
    if abs(rumbos[v] @ rumbos[v - 1]) > 0.8 or any(np.ptp(l[:, 0]) < LARGO_MINIMO / 2 for l in ojos):
        raise ErrorShowcase("No se distinguen las líneas. Traza dos a lo ancho, sobre y bajo los ojos, y una de la frente al mentón.")
    arriba, abajo = sorted(ojos, key=lambda l: l.mean(0)[1])
    return arriba, abajo, vertical


def _cruce(media, vertical) -> np.ndarray:
    """Dónde la línea del mentón corta a la de los ojos, sin salirse de su parte central."""
    a, r, s = media[0], media[1] - media[0], vertical[1] - vertical[0]
    c = vertical[0] - a
    t = (c[0] * s[1] - c[1] * s[0]) / (r[0] * s[1] - r[1] * s[0])
    return a + np.clip(t, 0.2, 0.8) * r


def cara_de_lineas(imagen: np.ndarray, lineas) -> Cara:
    """Cara y ojos de una imagen RGBA. Cada línea son dos puntos, como fracción de la imagen."""
    alto, ancho = imagen.shape[:2]
    arriba, abajo, vertical = _ordenar([np.array(l, float) * (ancho, alto) for l in lineas])
    media = (arriba + abajo) / 2
    cruce, menton = _cruce(media, vertical), vertical[1]
    largo, baja = np.linalg.norm(media[1] - media[0]), np.linalg.norm(menton - cruce)
    # Proporciones de una cara dibujada, medidas desde la altura de los ojos hasta el mentón.
    w = 0.9 * largo + 0.6 * baja
    y0, y1 = cruce[1] - 0.8 * baja, menton[1] + 0.1 * baja
    x0 = media.mean(0)[0] - w / 2
    alfa = imagen[..., 3:].astype(np.float32) / 255
    rgb = (imagen[..., :3] * alfa + 200 * (1 - alfa)).astype(np.uint8)
    return Cara(x0 / ancho, y0 / alto, w / ancho, (y1 - y0) / alto, _ojos(rgb, arriba, abajo, cruce))


def _ojos(rgb: np.ndarray, arriba, abajo, cruce) -> tuple[Ojo, ...]:
    """Un ojo a cada lado de la línea del mentón, entre las otras dos."""
    media = (arriba + abajo) / 2
    largo = np.linalg.norm(media[1] - media[0])
    # Se endereza la cara, con el cruce al centro: así un ojo inclinado se mira igual que uno derecho.
    ex, ey = (media[1] - media[0]) / largo
    giro = LINEA / largo * np.array([[ex, ey], [-ey, ex]])
    ida = np.c_[giro, LADO / 2 - giro @ cruce]
    vuelta = cv2.invertAffineTransform(ida)
    recta = cv2.warpAffine(rgb, ida, (LADO, LADO), borderMode=cv2.BORDER_REPLICATE,
                           flags=cv2.INTER_AREA if largo > LINEA else cv2.INTER_CUBIC)
    arriba, abajo, media = (l @ ida[:, :2].T + ida[:, 2] for l in (arriba, abajo, media))
    lab = cv2.cvtColor(cv2.GaussianBlur(recta, (0, 0), 1).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    gris = cv2.cvtColor(recta, cv2.COLOR_RGB2GRAY)
    # Nada por encima de la línea de arriba puede ser pestaña: ahí empieza el flequillo.
    fila, columna = np.mgrid[:LADO, :LADO]
    gris[fila < _en(arriba, columna) - 0.02 * LINEA] = 255
    alto, ancho = rgb.shape[:2]

    def volver(puntos):
        return en_puntos((np.array(puntos) * LADO @ vuelta[:, :2].T + vuelta[:, 2]) / (ancho, alto))

    ojos = [_marcar_ojo(gris, _caja_ojo(lab, arriba, abajo, punta - LADO / 2)) for punta in media[:, 0]]
    return tuple(Ojo(volver(o.abierto), volver(o.cerrado)) for o in ojos if o)


def _piel(lab, abajo, lado: float) -> np.ndarray:
    """El color que más se repite en la mejilla, bajo el ojo de ese lado y cerca de la nariz."""
    y = _en(abajo, LADO / 2 + 0.5 * lado)
    x0, x1 = sorted((LADO / 2 + 0.05 * lado, LADO / 2 + 0.45 * lado))
    y0 = int(np.clip(y + 0.03 * LINEA, 0, LADO - 12))
    zona = lab[y0:max(y0 + 8, int(min(LADO, y + 0.25 * LINEA))), int(x0):max(int(x0) + 4, int(x1))].reshape(-1, 3)
    _, grupo, cuantos = np.unique((zona // 5).astype(int), axis=0, return_inverse=True, return_counts=True)
    return zona[grupo.ravel() == cuantos.argmax()].mean(0)


def _caja_ojo(lab, arriba, abajo, lado: float) -> np.ndarray:
    """Recuadro (x, y, ancho, alto) que más parece un ojo. `lado` va del cruce a la punta de la línea."""
    piel = _piel(lab, abajo, lado)
    distinto = np.clip((np.linalg.norm((lab - piel) * (0.6, 1, 1), axis=2) - 7) / 12, 0, 1)
    oscuro = np.clip((piel[0] - lab[..., 0] - 18) / 30, 0, 1)
    distinto, oscuro = (cv2.integral(m.astype(np.float32)) for m in (distinto, oscuro))
    # Se prueban todos los tamaños razonables. El borde de arriba (t) y el de abajo (b) van
    # como fracción del espacio entre las dos líneas.
    centro, ancho, t, b = (v.ravel() for v in np.meshgrid(
        LADO / 2 + lado * np.arange(0.3, 0.85, 0.05),
        np.clip(abs(lado) * np.array([0.5, 0.58, 0.66, 0.74, 0.82, 0.9]), 0.15 * LINEA, 0.42 * LINEA),
        [-0.05, 0.05, 0.15, 0.25, 0.35], [-0.25, -0.15, -0.05, 0.05], indexing="ij"))
    techo, piso = _en(arriba, centro), _en(abajo, centro)
    espacio = np.maximum(piso - techo, 4)
    y, x = techo + t * espacio, centro - ancho / 2
    alto = piso + b * espacio - y

    def parte(suma, fx, fy, fw, fh):
        """Promedio dentro de una parte de cada recuadro, dada como fracción de él."""
        x0, y0, x1, y1 = (np.clip(v, 0, LADO).astype(int) for v in (
            x + fx * ancho, y + fy * alto, x + (fx + fw) * ancho, y + (fy + fh) * alto))
        return (suma[y1, x1] - suma[y0, x1] - suma[y1, x0] + suma[y0, x0]) / np.maximum((x1 - x0) * (y1 - y0), 1)

    # Un ojo no es del color de la piel, tiene la pestaña oscura arriba, la pupila al centro y piel debajo.
    nota = (0.8 * parte(distinto, 0.1, 0.1, 0.8, 0.8) + parte(oscuro, 0.12, 0, 0.76, 0.22)
            + 0.4 * parte(oscuro, 0.25, 0.25, 0.5, 0.5) - parte(distinto, 0.05, 1.03, 0.9, 0.15)
            - 0.35 * parte(oscuro, 0.1, -0.25, 0.8, 0.2))
    # A igual parecido, gana el de proporciones normales: centrado en su lado y de ancho parecido al otro.
    normal = 0.6 * (abs(lado) + LINEA / 2) / 2
    nota -= (5 * ((centro - LADO / 2) / lado - 0.57) ** 2 + 0.3 * ((ancho - normal) / normal * 3) ** 2
             + 0.6 * np.abs(t - 0.08) + 0.6 * np.abs(b + 0.05))
    n = nota.argmax()
    return np.array((x[n], y[n], ancho[n], alto[n]))


def _marcar_ojo(gris: np.ndarray, caja) -> Ojo | None:
    """Sigue la pestaña de arriba y supone el cierre en el borde de abajo, de esquina a esquina."""
    x, y, w, h = caja
    alto, ancho = gris.shape
    x0, x1 = max(0, int(x)), min(ancho, int(x + w) + 1)
    y0, y1 = max(0, int(y - 0.1 * h)), min(alto, int(y + h) + 1)
    trozo = gris[y0:y1, x0:x1].astype(np.float32)
    if min(trozo.shape) < 6:
        return None
    trozo = cv2.GaussianBlur(trozo, (0, 0), max(0.5, w * 0.02))
    oscuro, claro = np.percentile(trozo, (3, 90))
    if claro - oscuro < 25:
        return None
    pestana = trozo < oscuro + 0.35 * (claro - oscuro)
    puntos = []
    for u in np.linspace(0.05, 0.95, 7):
        columna = min(trozo.shape[1] - 1, int(u * trozo.shape[1]))
        filas = np.flatnonzero(pestana[:, columna])
        if len(filas):
            # Solo el primer tramo oscuro: más abajo está la pupila.
            fin = np.flatnonzero(np.diff(filas) > 1)
            tramo = filas[:fin[0] + 1] if len(fin) else filas
            puntos.append((x0 + columna, y0 + tramo[0] + min(len(tramo), 0.25 * h) / 4))
    if len(puntos) < 4:
        return None
    abierto = np.array(puntos)
    # Una punta que cae al otro lado del ojo es otra línea: se corrige con sus vecinas.
    abierto[1:-1, 1] = np.minimum(abierto[1:-1, 1], np.maximum(abierto[:-2, 1], abierto[2:, 1]))
    # Los dos párpados nacen en las esquinas del ojo, algo más abajo que las puntas de la pestaña.
    fondo = y + 0.95 * h
    esquinas = [(x + borde * w, punta + 0.4 * (fondo - punta)) for borde, punta in ((-0.04, abierto[0, 1]), (1.04, abierto[-1, 1]))]
    abierto = np.vstack([esquinas[0], abierto, esquinas[1]])
    # Cinco puntos por párpado bastan para la forma y son fáciles de arrastrar.
    abierto = curva(abierto, 1, 1)[np.linspace(0, PUNTOS_CURVA - 1, 5).round().astype(int)]
    cerrado = linea_cerrada(abierto[0], abierto[-1], (abierto[[0, -1], 0].mean(), fondo))
    return Ojo(en_puntos(abierto / (ancho, alto)), en_puntos(cerrado / (ancho, alto)))
