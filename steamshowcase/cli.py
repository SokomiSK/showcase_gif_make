"""Línea de comandos."""
import argparse
import ctypes
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2

from .motor.config import BYTES_POR_MB, cargar_config
from .motor.equipo import trabajos
from .motor.errores import ErrorShowcase, NecesitaPermiso
from .motor.dividir import Corte, dividir_y_exportar
from .motor.medios import alto_proporcional, cargar, medir
from .motor.proyecto import abrir_proyecto, exportar_proyecto

EJEMPLOS = """ejemplos:
  python -m steamshowcase export proyecto.json --out salida --ajustar
  python -m steamshowcase export animacion.gif --out salida --ajustar
  python -m steamshowcase export clip.mp4 --out salida --ajustar --mp4
  python -m steamshowcase export dibujo.png --out salida
  python -m steamshowcase split animacion.gif --out salida --ajustar
  python -m steamshowcase split animacion.gif --out salida --expositor ilustraciones
  python -m steamshowcase split clip.mp4 --out salida --alto 600 --escala 1.3 --x -80
"""

# argparse trae sus textos en inglés y no incluye traducción al español.
TRADUCCION = {
    "usage: ": "uso: ",
    "options": "opciones",
    "positional arguments": "argumentos",
    "show this help message and exit": "muestra esta ayuda y termina",
    "the following arguments are required: %s": "faltan estos argumentos: %s",
    "unrecognized arguments: %s": "argumentos desconocidos: %s",
    "argument %(argument_name)s: %(message)s": "argumento %(argument_name)s: %(message)s",
    "expected one argument": "necesita un valor",
    "invalid %(type)s value: %(value)r": "valor no válido: %(value)r",
    "%(prog)s: error: %(message)s\n": "%(prog)s: error: %(message)s\n",
}


def _rectangulo(texto: str) -> tuple[int, int, int, int]:
    try:
        x, y, ancho, alto = (int(v) for v in texto.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("usa cuatro números: x,y,ancho,alto") from None
    if min(x, y) < 0 or min(ancho, alto) < 1:
        raise argparse.ArgumentTypeError("la zona debe tener tamaño y no usar valores negativos")
    return x, y, ancho, alto


def _crear_parser(config) -> argparse.ArgumentParser:
    argparse._ = lambda texto: TRADUCCION.get(texto, texto)
    parser = argparse.ArgumentParser(
        prog="python -m steamshowcase", epilog=EJEMPLOS,
        description="Prepara piezas para los expositores del perfil de Steam. "
                    "Sin argumentos, abre la ventana.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    comandos = parser.add_subparsers(dest="comando", metavar="comando", title="comandos")
    e = comandos.add_parser(
        "export", help="exporta un proyecto guardado, o un archivo como pieza de 630 px",
        description="Exporta un proyecto .json con sus ajustes. Si recibe una imagen, un GIF "
                    "o un video, lo escala al ancho de la Ilustración destacada.",
        epilog=EJEMPLOS, formatter_class=argparse.RawDescriptionHelpFormatter)
    _opciones_comunes(e, config)
    e.set_defaults(expositor="destacada", alto=None, separacion=None, escala=1.0,
                   x=0, y=0, tira_alta=False)

    s = comandos.add_parser(
        "split", help="divide el archivo en las piezas de un expositor (5 para Workshop)",
        description="Encuadra el archivo y lo corta en piezas numeradas de izquierda a derecha.",
        epilog=EJEMPLOS, formatter_class=argparse.RawDescriptionHelpFormatter)
    _opciones_comunes(s, config)
    varios = [c for c, x in config.expositores.items() if len(x.anchos) > 1]
    s.add_argument("--expositor", choices=varios, default=varios[0],
                   help=f"expositor de destino; si falta, {varios[0]}")
    s.add_argument("--alto", type=_positivo, metavar="PX",
                   help="altura de las piezas; si falta, la que corresponde a la imagen")
    s.add_argument("--separacion", type=_no_negativo, metavar="PX",
                   help="píxeles que se descartan entre piezas")
    s.add_argument("--escala", type=_escala, default=1.0, metavar="N",
                   help="zoom de la imagen; 1 ocupa justo el ancho")
    s.add_argument("--x", type=int, default=0, metavar="PX", help="mueve la imagen a la derecha")
    s.add_argument("--y", type=int, default=0, metavar="PX", help="mueve la imagen hacia abajo")
    s.add_argument("--tira-alta", action="store_true",
                   help="crea además copias con el último byte cambiado de 3B a 21")
    return parser


def _positivo(texto: str) -> int:
    valor = int(texto)
    if valor < 1:
        raise argparse.ArgumentTypeError("debe ser mayor que 0")
    return valor


def _no_negativo(texto: str) -> int:
    valor = int(texto)
    if valor < 0:
        raise argparse.ArgumentTypeError("no puede ser negativo")
    return valor


def _escala(texto: str) -> float:
    valor = float(texto)
    if not 1 <= valor <= 5:
        raise argparse.ArgumentTypeError("debe estar entre 1 y 5: con menos quedarían márgenes")
    return valor


def _opciones_comunes(p, config) -> None:
    p.add_argument("archivo", type=Path, help="imagen, GIF o video de entrada; export acepta también un proyecto .json")
    p.add_argument("--out", type=Path, required=True, metavar="CARPETA", help="carpeta de salida")
    p.add_argument("--fps", type=int, choices=config.fps_permitidos,
                   metavar="{" + ",".join(map(str, config.fps_permitidos)) + "}",
                   help="fotogramas por segundo; si falta, se elige según el original")
    p.add_argument("--ajustar", action="store_true",
                   help="si pesa demasiado, busca la mejor calidad que entre en el límite")
    p.add_argument("--prioridad", type=_rectangulo, metavar="X,Y,ANCHO,ALTO",
                   help="zona cuyos colores se protegen, en píxeles del resultado sin cortar")
    p.add_argument("--mp4", action="store_true", help="guarda además un MP4 en buena calidad")


def _mostrar_progreso(fraccion: float, texto: str) -> None:
    if sys.stdout.isatty():
        fin = "\n" if fraccion >= 1 else ""
        print(f"\r{texto:<24}{fraccion:4.0%}", end=fin, flush=True)


def _mostrar_informe(informe, config) -> None:
    color = sys.stdout.isatty()
    if color:
        print()
        os.system("")  # activa los colores ANSI en la consola de Windows
    for n, pieza in enumerate(informe.piezas, 1):
        bien = pieza.peso < config.peso_maximo
        peso = f"{pieza.peso / BYTES_POR_MB:.2f} MB ({'dentro del' if bien else 'supera el'} límite)"
        if color:
            peso = f"\033[{32 if bien else 31}m{peso}\033[0m"
        detalle = f"{pieza.formato} {pieza.ancho}x{pieza.alto}"
        if len(pieza.tiempos) > 1:
            detalle += f", {len(pieza.tiempos)} fotogramas, {sum(pieza.tiempos) / 100:g} s"
            peso += f", {pieza.peso_por_fotograma / 1024:.1f} KB por fotograma"
        print(f"Pieza {n}: {detalle}, {peso}")
    if informe.ajustes:
        total = sum(p.peso for p in informe.piezas) / BYTES_POR_MB
        print(f"{informe.ajustes.fps} FPS, {informe.ajustes.colores} colores, {total:.2f} MB en total")
    for cambio in informe.cambios:
        print(f"Ajuste - {cambio}")
    for ruta in informe.rutas:
        print(f"Guardado: {ruta}")


def _elegir(opciones):
    """Muestra las salidas que bajan la calidad y pregunta cuál guardar."""
    print("\nCon la calidad normal pasa del peso permitido. Puede quedar así:")
    for n, o in enumerate(opciones, 1):
        a = o.ajustes
        print(f"  {n}. {a.fps} FPS, {a.colores} colores, {o.peso / BYTES_POR_MB:.1f} MB"
              + (", sin los cambios de color muy leves" if a.tolerancia else "")
              + ("" if a.grano else ", con el grano alisado"))
        for ruta in o.rutas:
            print(f"     Para verla: {ruta}")
    respuesta = input("¿Cuál se guarda? (número, o Enter para no guardar): ").strip()
    return opciones[int(respuesta) - 1] if respuesta in map(str, range(1, len(opciones) + 1)) else None


def _con_permiso(exportar):
    """Si hay que bajar la calidad, pregunta antes de guardar."""
    try:
        return exportar(_elegir if sys.stdin.isatty() else None)
    except NecesitaPermiso as aviso:
        raise ErrorShowcase(f"{aviso} No se bajó más la calidad porque no hay a quién preguntarle.") from None


def _exportar_proyecto(args, config) -> int:
    if args.fps or args.prioridad:
        raise ErrorShowcase("Con un proyecto, los FPS y la zona de colores se cambian desde la ventana.")
    proyecto = abrir_proyecto(args.archivo, config)
    informe = _con_permiso(lambda elegir: exportar_proyecto(
        proyecto, args.out, config, ajustar=args.ajustar, mp4=args.mp4, progreso=_mostrar_progreso,
        elegir=elegir))
    return _cerrar(informe, args, config)


def _exportar(args, config) -> int:
    expositor = config.expositores[args.expositor]
    separacion = expositor.separacion if args.separacion is None else args.separacion
    corte = Corte(expositor, 1, separacion, args.escala, args.x, args.y)
    alto = args.alto or alto_proporcional(*medir(args.archivo), corte.ancho_imagen)
    corte = replace(corte, alto=alto)
    clip = cargar(args.archivo, config.fps_permitidos, corte.ancho_imagen, args.fps)
    informe = _con_permiso(lambda elegir: dividir_y_exportar(
        clip, corte, args.out, f"{args.archivo.stem}_{expositor.clave}", config,
        prioridad=args.prioridad, ajustar=args.ajustar, mp4=args.mp4, tira_alta=args.tira_alta,
        originales=[args.archivo], progreso=_mostrar_progreso, elegir=elegir))
    codigo = _cerrar(informe, args, config)
    if not codigo and (args.mp4 or args.tira_alta) and not clip.animado:
        print("La imagen es fija: el MP4 y la tira alta solo se crean con animaciones.")
    return codigo


def _cerrar(informe, args, config) -> int:
    _mostrar_informe(informe, config)
    if informe.problemas:
        print("No se guardó nada porque hay problemas:", file=sys.stderr)
        for problema in informe.problemas:
            print(f"  - {problema}", file=sys.stderr)
        if informe.piezas[0].formato == "GIF" and not args.ajustar:
            print("Prueba de nuevo con --ajustar.", file=sys.stderr)
        return 1
    return 0


def _ceder_cpu() -> None:
    """Prioridad algo más baja: si otro programa necesita la CPU, Windows se la da primero.

    FFmpeg la hereda. Con el equipo libre se tarda lo mismo.
    """
    if sys.platform == "win32":
        nucleo = ctypes.windll.kernel32
        nucleo.SetPriorityClass(ctypes.c_void_p(nucleo.GetCurrentProcess()), subprocess.BELOW_NORMAL_PRIORITY_CLASS)


def main(argumentos: list[str] | None = None) -> int:
    # La animación ya procesa varios cuadros a la vez. Se configura una sola
    # vez al arrancar, antes de que la ventana o la CLI creen hilos de trabajo.
    _ceder_cpu()
    cv2.setNumThreads(trabajos(2))
    for salida in (sys.stdout, sys.stderr):
        # Un nombre con japonés no debe cortar el programa en una consola antigua.
        if hasattr(salida, "reconfigure"):
            salida.reconfigure(errors="replace")
    try:
        config = cargar_config()
        parser = _crear_parser(config)
        args = parser.parse_args(argumentos)
        if args.comando is None:
            # Se importa aquí para que los comandos no carguen Qt.
            from .interfaz.app import abrir
            return abrir(config)
        if args.comando == "export" and args.archivo.suffix.lower() == ".json":
            return _exportar_proyecto(args, config)
        return _exportar(args, config)
    except ErrorShowcase as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nProceso cancelado.", file=sys.stderr)
        return 130
