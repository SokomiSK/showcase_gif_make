"""Comprueba que las piezas cumplan lo que pide Steam."""
from .config import BYTES_POR_MB, Config, Expositor
from .inspeccion import Info


def validar(piezas: list[Info], expositor: Expositor, config: Config) -> list[str]:
    """Devuelve los problemas en lenguaje simple. Lista vacía: todo bien."""
    problemas = []
    if len(piezas) != len(expositor.anchos):
        problemas.append(f"{expositor.nombre} necesita {len(expositor.anchos)} pieza(s) "
                         f"y hay {len(piezas)}.")

    for n, (pieza, ancho) in enumerate(zip(piezas, expositor.anchos), 1):
        if pieza.ancho != ancho:
            problemas.append(f"La pieza {n} mide {pieza.ancho} px de ancho y debe medir {ancho} px.")
        if pieza.peso >= config.peso_maximo:
            problemas.append(f"La pieza {n} pesa {pieza.peso / BYTES_POR_MB:.2f} MB y el máximo "
                             f"es {config.peso_maximo / BYTES_POR_MB:g} MB.")
        if pieza.formato == "GIF":
            if any(t == 0 or 100 % t or 100 // t not in config.fps_permitidos
                   for t in pieza.tiempos):
                problemas.append(f"La pieza {n} tiene tiempos que no corresponden a los FPS permitidos.")
            if not pieza.infinito:
                problemas.append(f"La pieza {n} no se repite sin fin.")

    if len({p.formato for p in piezas}) > 1:
        problemas.append("Hay piezas en GIF y en PNG: todas deben usar el mismo formato.")
    elif len({p.tiempos for p in piezas}) > 1:
        problemas.append("Las piezas no tienen los mismos fotogramas y tiempos: se verían desfasadas.")
    return problemas
