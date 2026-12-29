"""Dibuja el párpado al cerrar los ojos."""
from dataclasses import dataclass

import cv2
import numpy as np

PUNTOS_CURVA = 24
HONDO = 0.25  # cuánto cuelga el párpado cerrado, respecto al ancho del ojo
FINO = 4  # bits de subpíxel que usa OpenCV al dibujar


@dataclass(frozen=True)
class Ojo:
    """Puntos como fracción de la imagen, marcados de un extremo al otro del ojo."""
    abierto: tuple[tuple[float, float], ...] = ()
    cerrado: tuple[tuple[float, float], ...] = ()
    piel: tuple[int, int, int] | None = None
    tonos: tuple[tuple[float, float, int, int, int], ...] = ()  # x, y y color de cada muestra de piel tomada a mano
    trazo: float = 1.0  # grosor de la línea del ojo cerrado

    @property
    def completo(self) -> bool:
        return self.marcado and self.piel is not None

    @property
    def marcado(self) -> bool:
        """Tiene los dos párpados, aunque falte el color."""
        return len(self.abierto) >= 2 and len(self.cerrado) >= 2


def ojo_de_marcas(esquina, otra, arriba, abajo, piel=None) -> Ojo:
    """Arma los dos párpados con cuatro puntos, siempre completos de esquina a esquina."""
    a, b, *medios = (np.array(p, float) for p in (esquina, otra, arriba, abajo))
    if a[0] > b[0]:
        a, b = b, a
    # Si se marcaron al revés, el de más arriba sigue siendo el párpado abierto.
    medios.sort(key=lambda p: p[1])
    u = np.linspace(0, 1, 5)[:, None]
    # La pestaña sube rápido en las esquinas y es más plana al centro.
    abierto = a + (b - a) * u + (medios[0] - (a + b) / 2) * (1 - np.abs(2 * u - 1) ** 2.6)
    return Ojo(en_puntos(abierto), en_puntos(linea_cerrada(a, b, medios[1])), piel)


def linea_cerrada(a, b, fondo) -> np.ndarray:
    """Curva suave de `a` a `b` que toca `fondo`. En un ojo alto bajan también las puntas, para que no quede una U."""
    a, b, fondo = (np.array(p, float) for p in (a, b, fondo))
    cae = fondo - (a + b) / 2
    hondo = min(1.0, HONDO * np.hypot(*(b - a)) / max(1e-9, np.hypot(*cae)))
    u = np.linspace(0, 1, 5)[:, None]
    return a + (b - a) * u + cae * (1 - hondo) + cae * hondo * 4 * u * (1 - u)


def en_puntos(curva) -> tuple:
    return tuple((float(x), float(y)) for x, y in curva)


def cierre(segundo: float, momento: float, dura: float, bucle: float) -> float:
    """Cuánto está cerrado el ojo: 0 abierto, 1 cerrado. Baja más rápido de lo que sube."""
    if dura <= 0:
        return 0.0
    # El módulo permite que un parpadeo cruce el final del bucle sin cortarse.
    avance = ((segundo - momento) % bucle) / dura
    if avance >= 1:
        return 0.0
    if avance < 0.35:
        v = avance / 0.35
    elif avance < 0.55:
        v = 1.0
    else:
        v = (1 - avance) / 0.45
    return v * v * (3 - 2 * v)


def curva(puntos, ancho: float, alto: float) -> np.ndarray:
    """Curva suave y con cantidad fija de puntos, ordenada de una esquina del ojo a la otra."""
    # Se respeta el orden en que vienen. Si están salteados, como en marcas viejas, se ordenan por x.
    ordenes = [np.array(q, float) * (ancho, alto) for q in (puntos, sorted(map(tuple, puntos)))]
    p = min(ordenes, key=lambda q: np.hypot(*np.diff(q, axis=0).T).sum())
    if p[0, 0] > p[-1, 0]:
        p = p[::-1]
    largo = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if largo[-1] == 0:
        return np.repeat(p[:1], PUNTOS_CURVA, 0)
    # Con hasta 5 puntos la curva pasa justo por ellos; con más, uno de grado 3 suaviza el pulso.
    u, destino = largo / largo[-1], np.linspace(0, 1, PUNTOS_CURVA)
    grado = len(p) - 1 if len(p) <= 5 else 3
    return np.stack([np.polyval(np.polyfit(u, p[:, c], grado), destino) for c in (0, 1)], 1)


class Parpado:
    """Prepara un ojo para un tamaño de imagen y lo dibuja con cualquier cierre."""

    def __init__(self, ojo: Ojo, imagen: np.ndarray):
        alto, ancho = imagen.shape[:2]
        self.abierto = curva(ojo.abierto, ancho, alto)
        self.cerrado = curva(ojo.cerrado, ancho, alto)
        self.piel = np.array(ojo.piel, np.float32)
        self.tonos = [(x * ancho, y * alto, np.array(color, np.float32)) for x, y, *color in ojo.tonos]
        self.grosor = max(1.0, np.ptp(self.abierto[:, 0]) * 0.09)
        # Una línea más fina no achica lo que se tapa: la pestaña original asomaría por arriba.
        self.linea = max(1.0, self.grosor * ojo.trazo)
        # El color de la pestaña sale de lo más oscuro alrededor del párpado abierto.
        x = np.clip(self.abierto[:, 0].round().astype(int), 0, ancho - 1)
        y = np.clip(self.abierto[:, 1].round().astype(int), 0, alto - 1)
        r = max(1, round(self.grosor))
        cerca = np.concatenate([imagen[np.clip(y + d, 0, alto - 1), x, :3] for d in range(-r, r + 1)])
        brillo = cerca.astype(int).sum(1)
        self.pestana = cerca[brillo <= np.percentile(brillo, 15)].mean(0).astype(np.float32)
        # Se trabaja en un recuadro chico alrededor del ojo para que sea rápido.
        todo = np.concatenate([self.abierto, self.cerrado])
        margen = int(max(self.grosor, self.linea) * 4) + 3
        x0, y0 = np.maximum(todo.min(0).astype(int) - margen, 0)
        x1, y1 = todo.max(0).astype(int) + margen
        self._origen = np.array([x0, y0])
        self.cuadro = np.s_[y0:y1, x0:x1]
        self._color = self._color_de_piel(imagen.shape) if self.tonos else self.piel

    def _color_de_piel(self, forma) -> np.ndarray:
        """Color del párpado en cada píxel, según las muestras tomadas arriba y abajo del ojo."""
        ys, xs = (np.arange(s.start, min(s.stop, lado), dtype=np.float32) for s, lado in zip(self.cuadro, forma))
        linea = lambda x: np.interp(x, self.abierto[:, 0], (self.abierto[:, 1] + self.cerrado[:, 1]) / 2)
        filas = []
        for arriba in (True, False):
            # Cada fila cambia de color a lo ancho, de una muestra a la siguiente.
            t = sorted((t for t in self.tonos if (t[1] < linea(t[0])) == arriba), key=lambda t: t[0])
            filas.append(np.stack([np.interp(xs, [q[0] for q in t], [q[2][c] for q in t]) for c in range(3)], 1) if t else None)
        arriba, abajo = (f if f is not None else otra for f, otra in (filas, filas[::-1]))
        y0, y1 = self.abierto[:, 1].min(), self.cerrado[:, 1].max()
        v = np.clip((ys - y0) / max(1, y1 - y0), 0, 1)[:, None, None]
        return (arriba * (1 - v) + abajo * v).astype(np.float32)

    def dibujar(self, capa: np.ndarray, cerrado: float) -> None:
        """Modifica `capa` (RGBA float, multiplicada por su alfa)."""
        if cerrado <= 0:
            return
        actual = self.abierto + (self.cerrado - self.abierto) * cerrado
        borde = max(1, round(self.grosor * 1.25))

        def piel(mascara, origen):
            contorno = [_enteros(np.concatenate([self.abierto, actual[::-1]]) - origen)]
            cv2.fillPoly(mascara, contorno, 255, cv2.LINE_AA, FINO)
            # Un trazo por arriba tapa la pestaña original. Por abajo no: se vería como un borde claro.
            cv2.polylines(mascara, [_enteros(self.abierto - origen)], False, 255, borde, cv2.LINE_AA, FINO)

        def pestana(mascara, origen):
            # Más gruesa al centro y fina en las puntas, como un trazo de tinta.
            medio = self.linea / 2 * np.sin(np.linspace(0.12, np.pi - 0.12, PUNTOS_CURVA)) ** 0.6
            medio = np.stack([np.zeros_like(medio), medio], 1)
            trazo = np.concatenate([actual - medio, (actual + medio)[::-1]])
            cv2.fillPoly(mascara, [_enteros(trazo - origen)], 255, cv2.LINE_AA, FINO)

        self._mezclar(capa, piel, self._color)
        self._mezclar(capa, pestana, self.pestana)

    def _mezclar(self, capa, dibujar, color) -> None:
        recorte = capa[self.cuadro]
        if not recorte.size:
            return
        mascara = np.zeros(recorte.shape[:2], np.uint8)
        dibujar(mascara, self._origen)
        m = cv2.GaussianBlur(mascara, (0, 0), 0.6).astype(np.float32)[..., None] / 255
        recorte[..., :3] += (color * recorte[..., 3:] / 255 - recorte[..., :3]) * m


def _enteros(puntos: np.ndarray) -> np.ndarray:
    return np.rint(puntos * 2 ** FINO).astype(np.int32)
