"""Lee los datos reales de un GIF o PNG directamente de sus bytes."""
import struct
from dataclasses import dataclass
from pathlib import Path

from .errores import ErrorShowcase


@dataclass(frozen=True)
class Info:
    formato: str
    ancho: int
    alto: int
    tiempos: tuple[int, ...]  # centésimas de segundo por fotograma
    peso: int  # bytes
    infinito: bool = False

    @property
    def peso_por_fotograma(self) -> float:
        return self.peso / len(self.tiempos)


def inspeccionar(ruta: Path) -> Info:
    datos = Path(ruta).read_bytes()
    try:
        if datos.startswith(b"\x89PNG\r\n\x1a\n"):
            ancho, alto = struct.unpack(">II", datos[16:24])
            return Info("PNG", ancho, alto, (0,), len(datos))
        if datos[:6] in (b"GIF87a", b"GIF89a"):
            return _leer_gif(datos)
    except (IndexError, struct.error) as error:
        raise ErrorShowcase(f"El archivo está dañado: {ruta}") from error
    raise ErrorShowcase(f"El archivo no es GIF ni PNG: {ruta}")


def _tabla(marca: int) -> int:
    """Bytes que ocupa una tabla de colores según su byte de marcas."""
    return 3 * 2 ** ((marca & 7) + 1) if marca & 0x80 else 0


def _saltar_bloques(datos: bytes, i: int) -> int:
    while datos[i]:
        i += datos[i] + 1
    return i + 1


def _leer_gif(datos: bytes) -> Info:
    ancho, alto, marca = struct.unpack("<HHB", datos[6:11])
    i = 13 + _tabla(marca)
    tiempos, demora, infinito = [], 0, False
    # 0x3B cierra el archivo. Las tiras altas terminan en 0x21, sin nada detrás.
    while datos[i] != 0x3B and i < len(datos) - 1:
        if datos[i] == 0x21:
            if datos[i + 1] == 0xF9:
                demora = struct.unpack("<H", datos[i + 4:i + 6])[0]
            elif datos[i + 3:i + 14] == b"NETSCAPE2.0":
                infinito = datos[i + 16:i + 18] == b"\0\0"
            i = _saltar_bloques(datos, i + 2)
        elif datos[i] == 0x2C:
            tiempos.append(demora)
            # +1 salta el byte de tamaño de código, previo a los datos.
            i = _saltar_bloques(datos, i + 10 + _tabla(datos[i + 9]) + 1)
        else:
            raise IndexError
    return Info("GIF", ancho, alto, tuple(tiempos), len(datos), infinito)
