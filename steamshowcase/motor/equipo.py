"""Cuánto puede pedirle el programa a este equipo, para no dejarlo pegado."""
import ctypes
import os
import sys

from .errores import ErrorShowcase


def hilos_del_equipo() -> int:
    return os.cpu_count() or 1


def trabajos(maximo: int) -> int:
    """Tareas a la vez: una cada cuatro hilos del equipo, hasta `maximo`."""
    return max(1, min(maximo, hilos_del_equipo() // 4))


class _Memoria(ctypes.Structure):
    _fields_ = [("medida", ctypes.c_uint32), ("uso", ctypes.c_uint32),
                *((n, ctypes.c_uint64) for n in ("total", "libre", "a", "b", "c", "d", "e"))]


def memoria_libre() -> int | None:
    """Bytes de RAM que se pueden usar sin recurrir al disco. None si no se puede saber."""
    if sys.platform != "win32":
        return None
    datos = _Memoria(medida=ctypes.sizeof(_Memoria))
    return datos.libre if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(datos)) else None


def exigir_memoria(necesaria: float, consejo: str) -> None:
    """Avisa antes de empezar. Sin RAM, Windows usa el disco y el equipo entero se pega."""
    libre = memoria_libre()
    if libre is not None and necesaria > libre:
        raise ErrorShowcase(f"Hacen falta unos {necesaria / 1e9:.1f} GB de memoria y hay {libre / 1e9:.1f} GB libres. "
                            f"Cierra otros programas{consejo}.")
