"""Busca FFmpeg y lo ejecuta permitiendo cancelar."""
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from threading import Event, Thread

from .errores import Cancelado, ErrorShowcase

AYUDA_INSTALACION = (
    "No se encontró FFmpeg, que hace falta para leer video y crear los GIF.\n"
    "Abre Iniciar.cmd para instalarlo, o copia ffmpeg.exe y ffprobe.exe en la carpeta bin del proyecto o agrégalos al PATH."
)


@lru_cache
def buscar(programa: str) -> str:
    local = Path(__file__).resolve().parents[2] / "bin" / (programa + (".exe" if os.name == "nt" else ""))
    if local.is_file():
        return str(local)
    ruta = shutil.which(programa)
    if ruta:
        return ruta
    # Una terminal abierta antes de instalar conserva el PATH viejo,
    # así que también se revisa la carpeta donde instala winget.
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/WinGet/Packages"
    for candidata in sorted(base.glob(f"Gyan.FFmpeg*/*/bin/{programa}.exe"), reverse=True):
        return str(candidata)
    raise ErrorShowcase(AYUDA_INSTALACION)


def ejecutar(programa: str, argumentos: list[str], entrada=None, cancelado=None) -> bytes:
    """Ejecuta el programa y devuelve su salida. `cancelado` es un threading.Event."""
    # Incluso si un contenedor contiene enlaces, solo se leen archivos o
    # la entrada estándar. FFmpeg aplica la opción a una entrada cada vez.
    locales = []
    for argumento in argumentos:
        if argumento == "-i":
            locales.extend(["-protocol_whitelist", "file,pipe"])
        locales.append(argumento)
    codigo, salida, errores = correr([buscar(programa), "-v", "error", *locales], entrada, cancelado)
    if codigo:
        detalle = errores.decode("utf-8", "replace").strip()
        raise ErrorShowcase(f"FFmpeg no pudo procesar el archivo:\n{detalle}")
    return salida


def correr(comando: list[str], entrada=None, cancelado=None) -> tuple[int, bytes, bytes]:
    """Ejecuta un proceso sin ventana y devuelve (código, salida, errores). Se corta al cancelar."""
    proceso = subprocess.Popen(
        comando,
        stdin=subprocess.PIPE if entrada is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # Evita que aparezca una consola cuando se usa desde la ventana.
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    # communicate() bloquea hasta terminar, así que otro hilo atiende la cancelación.
    terminado = Event()

    def vigilar():
        while not terminado.wait(0.1):
            if cancelado.is_set():
                proceso.kill()
                return

    if cancelado is not None:
        Thread(target=vigilar, daemon=True).start()
    try:
        salida, errores = proceso.communicate(input=entrada)
    except BaseException:
        proceso.kill()
        raise
    finally:
        terminado.set()
    if cancelado is not None and cancelado.is_set():
        raise Cancelado()
    return proceso.returncode, salida, errores
