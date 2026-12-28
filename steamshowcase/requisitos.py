"""Dice qué falta instalar, sin abrir el programa. Lo usan Iniciar.cmd e instalar.ps1."""
import sys
from importlib.util import find_spec

from .motor import ffmpeg
from .motor.errores import ErrorShowcase


def faltantes() -> list[str]:
    faltan = []
    # Solo se buscan, no se cargan: así no se nota al abrir el programa.
    if any(find_spec(nombre) is None for nombre in ("PySide6", "cv2", "numpy")):
        faltan.append("librerias")
    try:
        ffmpeg.buscar("ffmpeg")
        ffmpeg.buscar("ffprobe")
    except ErrorShowcase:
        faltan.append("ffmpeg")
    return faltan


if __name__ == "__main__":
    faltan = faltantes()
    print(*faltan, sep="\n")
    sys.exit(bool(faltan))
