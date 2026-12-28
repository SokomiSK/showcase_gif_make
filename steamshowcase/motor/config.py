"""Lee los requisitos de Steam desde config/steam.json."""
import json
from dataclasses import dataclass
from pathlib import Path

from .errores import ErrorShowcase

RUTA_CONFIG = Path(__file__).resolve().parents[2] / "config" / "steam.json"

# Steam no aclara si su MB es de 1000 o 1024. Se usa el más chico para no pasarse.
BYTES_POR_MB = 1_000_000

# Lo máximo que admiten los expositores. El archivo puede pedir menos, nunca más.
TOPE_MB, TOPE_ANCHO = 5, 770  # el más ancho es Workshop: cinco piezas de 150 y sus separaciones


@dataclass(frozen=True)
class Expositor:
    clave: str
    nombre: str
    anchos: tuple[int, ...]
    separacion: int = 0  # píxeles que Steam deja entre piezas


@dataclass(frozen=True)
class Config:
    peso_maximo: int  # en bytes
    peso_objetivo: int  # en bytes
    fps_permitidos: tuple[int, ...]
    expositores: dict[str, Expositor]


def cargar_config(ruta: Path = RUTA_CONFIG) -> Config:
    try:
        # utf-8-sig acepta también el BOM que agregan algunos editores de Windows.
        datos = json.loads(Path(ruta).read_text(encoding="utf-8-sig"))
        config = Config(
            peso_maximo=int(datos["peso_maximo_mb"] * BYTES_POR_MB),
            peso_objetivo=int(datos["peso_objetivo_mb"] * BYTES_POR_MB),
            fps_permitidos=tuple(sorted(int(f) for f in datos["fps_permitidos"])),
            expositores={
                clave: Expositor(clave, e["nombre"], tuple(int(a) for a in e["anchos"]),
                                 int(e.get("separacion", 0)))
                for clave, e in datos["expositores"].items()
            },
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ErrorShowcase(f"No se pudo leer la configuración {ruta}: {error!r}") from error

    # El GIF guarda los tiempos en centésimas: 100/fps tiene que ser entero.
    malos = [f for f in config.fps_permitidos if f <= 0 or 100 % f]
    if malos or not config.fps_permitidos:
        raise ErrorShowcase(f"En {ruta}, estos FPS no dan tiempos exactos en un GIF: {malos}")
    if not 0 < config.peso_objetivo <= config.peso_maximo:
        raise ErrorShowcase(f"En {ruta}, el peso objetivo debe ser mayor que 0 y no superar el máximo.")
    if config.peso_maximo > TOPE_MB * BYTES_POR_MB \
            or any(sum(e.anchos) + e.separacion * (len(e.anchos) - 1) > TOPE_ANCHO for e in config.expositores.values()):
        raise ErrorShowcase(f"En {ruta}, las medidas superan lo que admite Steam: {TOPE_MB} MB y {TOPE_ANCHO} px de ancho.")
    return config
