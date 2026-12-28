"""Cuantización de color por subdivisión de cajas en el espacio Lab."""
from heapq import heappop, heappush

import numpy as np


def dividir_colores(lab: np.ndarray, pesos: np.ndarray, cantidad: int):
    """Separa primero la caja con más variación y corta por el eje de mayor contraste.

    Cada color pertenece a una sola caja. Se elige el corte que más reduce
    el error cuadrático, sin iteraciones de ajuste ni inicialización aleatoria.
    """
    pendientes, listas = [], []

    def agregar(indices):
        if len(indices) < 2:
            listas.append(indices)
            return
        p = pesos[indices, None]
        valores = lab[indices]
        media = (valores * p).sum(0) / p.sum()
        variacion = (p * (valores - media) ** 2).sum(0)
        eje = int(variacion.argmax())
        if variacion[eje] < 1e-9:
            listas.append(indices)
        else:
            heappush(pendientes, (-variacion[eje], int(indices[0]), eje, indices))

    agregar(np.arange(len(lab)))
    while pendientes and len(pendientes) + len(listas) < cantidad:
        _, _, eje, indices = heappop(pendientes)
        orden = indices[np.argsort(lab[indices, eje], kind="stable")]
        valores = lab[orden, eje]
        p = np.cumsum(pesos[orden], dtype=float)
        suma = np.cumsum(valores * pesos[orden], dtype=float)
        ganancia = (suma[:-1] - p[:-1] * (suma[-1] / p[-1])) ** 2 / (p[:-1] * (p[-1] - p[:-1]))
        ganancia[valores[1:] == valores[:-1]] = -1
        corte = int(ganancia.argmax()) + 1
        agregar(orden[:corte])
        agregar(orden[corte:])
    return listas + [caja[-1] for caja in pendientes]
