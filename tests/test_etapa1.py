import hashlib
from dataclasses import replace
from threading import Event, Timer
from time import perf_counter

import numpy as np
import pytest

from steamshowcase.cli import main
from steamshowcase.motor import equipo, ffmpeg
from steamshowcase.motor.config import cargar_config
from steamshowcase.motor.errores import Cancelado, ErrorShowcase, NecesitaPermiso
from steamshowcase.motor.exportar import TOLERANCIAS, Ajustes, _pasos, alisar, asentar, exportar, guardar_png, remuestrear
from steamshowcase.motor.inspeccion import inspeccionar
from steamshowcase.motor.medios import Clip, cargar, elegir_fps, leer_imagen
from steamshowcase.motor.paleta import Paletas

CONFIG = cargar_config()
DESTACADA = CONFIG.expositores["destacada"]
WORKSHOP = CONFIG.expositores["workshop"]


def animacion(ancho=630, alto=120, cantidad=10, fps=25, ruido=0):
    """Degradado que se desplaza en un ciclo completo, con ruido opcional para que pese."""
    y, x = np.mgrid[:alto, :ancho]
    azar = np.random.default_rng(1)
    cuadros = np.full((cantidad, alto, ancho, 4), 255, np.uint8)
    for i in range(cantidad):
        fase = 2 * np.pi * i / cantidad
        base = np.stack([np.sin(x / 40 + fase), np.sin(y / 30 - fase), np.cos((x + y) / 50 + fase)], 2)
        base = 127 + 100 * base + azar.normal(0, ruido, base.shape)
        cuadros[i, ..., :3] = np.clip(base, 0, 255)
    return Clip(cuadros, fps)


@pytest.mark.parametrize("fps", CONFIG.fps_permitidos)
def test_gif_conserva_fotogramas_tiempos_y_ancho(tmp_path, fps):
    informe = exportar([animacion(fps=fps)], DESTACADA, tmp_path, "a", CONFIG)
    info = inspeccionar(informe.rutas[0])
    assert not informe.problemas
    assert info.tiempos == (100 // fps,) * 10
    assert info.ancho == 630 and info.infinito


def test_gif_quieto_no_pierde_fotogramas(tmp_path):
    # Una tira sin movimiento debe durar lo mismo que las demás.
    clip = animacion()
    quieto = Clip(np.repeat(clip.fotogramas[:1], 10, 0), 25)
    informe = exportar([quieto], DESTACADA, tmp_path, "a", CONFIG)
    assert informe.piezas[0].tiempos == (4,) * 10


def test_ajustar_entra_en_el_peso_sin_cambiar_ancho_ni_duracion(tmp_path):
    clip = animacion(alto=100, cantidad=20, ruido=12)
    pesa = exportar([clip], DESTACADA, tmp_path / "antes", "a", CONFIG).piezas[0].peso
    config = replace(CONFIG, peso_objetivo=int(pesa * 0.75), peso_maximo=int(pesa * 0.8))
    tmp_path /= "s"
    tmp_path.mkdir()
    assert exportar([clip], DESTACADA, tmp_path, "a", config).problemas
    assert not list(tmp_path.iterdir())  # con problemas no se guarda nada
    informe = exportar([clip], DESTACADA, tmp_path, "a", config, ajustar=True)
    info = informe.piezas[0]
    assert informe.cambios and not informe.problemas
    assert info.peso <= config.peso_objetivo and info.ancho == 630 and sum(info.tiempos) == 80


def test_ajustar_avisa_si_es_imposible(tmp_path):
    config = replace(CONFIG, peso_objetivo=2000, peso_maximo=2100)
    with pytest.raises(ErrorShowcase, match="Acorta"):
        exportar([animacion(cantidad=4, ruido=12)], DESTACADA, tmp_path, "a", config, ajustar=True,
                 elegir=lambda opciones: pytest.fail("no hay nada para elegir"))


def test_no_baja_de_128_colores_sin_permiso(tmp_path):
    config = replace(CONFIG, peso_objetivo=2000, peso_maximo=2100)
    with pytest.raises(NecesitaPermiso):
        exportar([animacion(cantidad=4, ruido=12)], DESTACADA, tmp_path, "a", config, ajustar=True)
    assert not list(tmp_path.iterdir())


def test_cinco_piezas_se_ajustan_sincronizadas(tmp_path):
    # Solo la última pesa mucho, pero el ajuste tiene que valer para todas.
    piezas = [animacion(150, 100, 20, ruido=r) for r in (0, 0, 0, 0, 14)]
    pesa = max(p.peso for p in exportar(piezas, WORKSHOP, tmp_path / "antes", "t", CONFIG).piezas)
    config = replace(CONFIG, peso_objetivo=int(pesa * 0.75), peso_maximo=int(pesa * 0.8))
    informe = exportar(piezas, WORKSHOP, tmp_path, "t", config, ajustar=True)
    assert not informe.problemas and informe.cambios
    assert len({p.tiempos for p in informe.piezas}) == 1
    assert [r.name for r in informe.rutas] == [f"t_{n}.gif" for n in range(1, 6)]


def test_validacion_detecta_ancho_y_cantidad(tmp_path):
    problemas = exportar([animacion(ancho=600)], DESTACADA, tmp_path, "a", CONFIG).problemas
    assert "600 px" in problemas[0]
    problemas = exportar([animacion(150)], WORKSHOP, tmp_path, "a", CONFIG).problemas
    assert "necesita 5" in problemas[0]


def test_paleta_protege_la_zona_prioritaria():
    clip = animacion(200, 200, 1)
    ojo = np.zeros((200, 200), bool)
    ojo[50:54, 50:54] = True
    clip.fotogramas[0][ojo, :3] = (250, 10, 160)

    def distancia(zonas):
        colores = Paletas([clip.fotogramas[..., :3]], zonas).crear(32).reshape(-1, 4)[:, :3].astype(int)
        return np.abs(colores - (250, 10, 160)).sum(1).min()

    assert distancia([ojo]) <= 2
    assert distancia([ojo]) <= distancia(None)


def bloques(ruta):
    """Cuadro (x, y, ancho, alto) y forma de borrado de cada fotograma del GIF."""
    datos, lista, borrado = ruta.read_bytes(), [], 0
    i = 13 + 3 * 2 ** ((datos[10] & 7) + 1)
    while datos[i] != 0x3B:
        if datos[i] == 0x21:
            if datos[i + 1] == 0xF9:
                borrado = datos[i + 3] >> 2 & 7
            i += 2
        else:
            assert not datos[i + 9] & 0x80  # sin paleta propia: solo vale la global
            lista.append((np.frombuffer(datos[i + 1:i + 9], "<u2").tolist(), borrado))
            i += 11
        while datos[i]:
            i += datos[i] + 1
        i += 1
    return lista


def test_gif_opaco_y_solo_con_lo_que_cambia(tmp_path):
    quieto = animacion(cantidad=1).fotogramas
    clip = Clip(np.repeat(quieto, 6, 0), 20)
    clip.fotogramas[:, :, 500:, 3] = 0  # lo transparente se aplana sobre negro
    for i, f in enumerate(clip.fotogramas):
        f[40:60, 100 + 10 * i:120 + 10 * i, :3] = 255
    ruta = exportar([clip], DESTACADA, tmp_path, "a", CONFIG).rutas[0]
    cuadros = bloques(ruta)
    assert {b for _, b in cuadros} == {1}
    assert cuadros[0][0] == [0, 0, 630, 120]
    assert all(w * h < 0.05 * 630 * 120 for (_, _, w, h), _ in cuadros[1:])
    vuelta = cargar(ruta, CONFIG.fps_permitidos).fotogramas
    assert (vuelta[..., 3] == 255).all() and vuelta[:, :, 505:, :3].max() < 12


def test_la_paleta_deja_un_lugar_para_lo_que_no_cambia():
    clip = animacion(200, 200, 1, ruido=20)
    assert len(np.unique(Paletas([clip.fotogramas[..., :3]]).crear(256).reshape(-1, 4), axis=0)) <= 255


def test_orden_de_ajustar():
    normales, extra = _pasos(25)
    assert normales == [Ajustes(25, 256), Ajustes(20, 256), Ajustes(20, 192), Ajustes(20, 128)]
    assert all(a.fps < 20 or a.colores < 128 for a in extra)


def test_remuestrear_conserva_la_duracion():
    assert remuestrear(animacion(8, 8, 100, 25), 10).cantidad == 40


def test_elegir_fps():
    assert [elegir_fps(f, CONFIG.fps_permitidos) for f in (8, 12.5, 23.976, 30, 60)] == [10, 20, 25, 25, 25]


def test_mp4_y_carga_de_video(tmp_path):
    clip = animacion(alto=121)
    informe = exportar([clip], DESTACADA, tmp_path, "a", CONFIG, mp4=clip)
    video = cargar(informe.rutas[1], CONFIG.fps_permitidos)
    assert (video.cantidad, video.fps, video.ancho, video.alto) == (10, 25, 630, 122)


def test_cancelar_no_deja_archivos(tmp_path):
    cancelado = Event()
    cancelado.set()
    with pytest.raises(Cancelado):
        exportar([animacion()], DESTACADA, tmp_path / "s", "a", CONFIG, cancelado=cancelado)
    assert not (tmp_path / "s").exists()


def test_cancelar_a_mitad_responde_rapido():
    # Sin cancelar, esta fuente de FFmpeg tardaría 60 s.
    cancelado = Event()
    Timer(0.5, cancelado.set).start()
    inicio = perf_counter()
    with pytest.raises(Cancelado):
        ffmpeg.ejecutar("ffmpeg", ["-re", "-f", "lavfi", "-i", "testsrc=d=60", "-f", "null", "-"],
                        cancelado=cancelado)
    assert perf_counter() - inicio < 5


def test_no_reemplaza_el_original(tmp_path):
    original = tmp_path / "a.png"
    guardar_png(animacion(cantidad=1).fotogramas[0], original)
    with pytest.raises(ErrorShowcase, match="original"):
        exportar([cargar(original, CONFIG.fps_permitidos)], DESTACADA, tmp_path, "a", CONFIG,
                 originales=[original])


def test_cli_con_tildes_y_japones(tmp_path, capsys):
    original = tmp_path / "ilustración 桜.png"
    guardar_png(animacion(900, 300, 1).fotogramas[0], original)
    antes = hashlib.sha256(original.read_bytes()).digest()
    assert main(["export", str(original), "--out", str(tmp_path / "salida")]) == 0
    salida = tmp_path / "salida" / "ilustración 桜_destacada.png"
    assert leer_imagen(salida).shape == (210, 630, 4)
    assert hashlib.sha256(original.read_bytes()).digest() == antes


def test_cli_errores_simples(tmp_path, capsys):
    assert main(["export", "no_existe.gif", "--out", str(tmp_path)]) == 1
    assert "No existe el archivo" in capsys.readouterr().err


def test_falta_ffmpeg_explica_como_instalar(monkeypatch, tmp_path):
    ffmpeg.buscar.cache_clear()
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda _: None)
    # El instalador deja FFmpeg en bin/, así que la prueba busca en otra carpeta.
    monkeypatch.setattr(ffmpeg, "__file__", str(tmp_path / "a" / "b" / "ffmpeg.py"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    with pytest.raises(ErrorShowcase, match="ffmpeg.exe"):
        ffmpeg.buscar("ffmpeg")
    ffmpeg.buscar.cache_clear()


@pytest.mark.parametrize("hilos,esperado", [(1, 1), (2, 1), (4, 1), (8, 2), (12, 3), (32, 3)])
def test_un_equipo_chico_recibe_menos_trabajo(monkeypatch, hilos, esperado):
    monkeypatch.setattr(equipo, "hilos_del_equipo", lambda: hilos)
    assert equipo.trabajos(3) == esperado


def test_avisa_si_no_alcanza_la_memoria(monkeypatch):
    assert equipo.memoria_libre() is None or equipo.memoria_libre() > 0
    monkeypatch.setattr(equipo, "memoria_libre", lambda: 500_000_000)
    equipo.exigir_memoria(400_000_000, "")
    with pytest.raises(ErrorShowcase, match="Cierra otros programas"):
        equipo.exigir_memoria(900_000_000, "")


def test_una_imagen_que_no_cabe_en_memoria_avisa_antes_de_agrandarla(monkeypatch, tmp_path):
    guardar_png(np.full((400, 400, 4), 200, np.uint8), tmp_path / "a.png")
    monkeypatch.setattr(equipo, "memoria_libre", lambda: 50_000_000)
    assert cargar(tmp_path / "a.png", CONFIG.fps_permitidos, 630).ancho == 630
    with pytest.raises(ErrorShowcase, match="zoom"):
        cargar(tmp_path / "a.png", CONFIG.fps_permitidos, 3000)


# --- Elegir antes de bajar la calidad ---

def pesado(carpeta):
    """Un clip con ruido leve que cambia en cada cuadro, y un peso en el que no entra con la calidad normal."""
    ruido = np.random.default_rng(3).integers(-5, 6, (20, 80, 630, 1))
    cuadros = np.repeat(animacion(alto=80, cantidad=1).fotogramas, 20, 0)
    cuadros[..., :3] = np.clip(cuadros[..., :3].astype(int) + ruido, 0, 255)
    clip = Clip(cuadros, 20)
    pesa = exportar([clip], DESTACADA, carpeta / "entero", "a", CONFIG).piezas[0].peso
    return clip, replace(CONFIG, peso_objetivo=int(pesa * 0.3), peso_maximo=int(pesa * 0.32))


def test_asentar_no_acumula_diferencia():
    rampa = np.repeat(np.arange(0, 120, 3, np.uint8), 5 * 6 * 3).reshape(40, 5, 6, 3)
    copia = rampa.copy()
    nueva = asentar(rampa, 8)
    assert np.array_equal(rampa, copia)  # el original se usa después con otros ajustes
    assert np.abs(nueva.astype(int) - rampa).max() <= 8
    assert 0 < len(np.unique(nueva)) < 40


def test_alisar_quita_el_grano_y_deja_las_lineas():
    base = np.full((1, 60, 60, 3), 128, np.uint8)
    base[:, :, 30:33] = 10
    grano = (base.astype(int) + np.random.default_rng(1).integers(-6, 7, base.shape)).clip(0, 255).astype(np.uint8)
    lisa = alisar(grano).astype(int)
    assert lisa[0, :, 5:25].std() < 0.7 * grano[0, :, 5:25].std() and abs(lisa[0, :, 31] - 10).max() < 12


def test_para_bajar_la_calidad_se_elige_entre_las_salidas(tmp_path):
    clip, config = pesado(tmp_path)
    with pytest.raises(NecesitaPermiso):
        exportar([clip], DESTACADA, tmp_path / "b", "b", config, ajustar=True)
    vistas = []

    def elegir(n):
        def responder(opciones):
            vistas.append(opciones)
            assert all(r.is_file() for o in opciones for r in o.rutas)  # se pueden ver antes de elegir
            return None if n is None else opciones[n]
        return responder

    for n in (0, 1):
        informe = exportar([clip], DESTACADA, tmp_path / str(n), "c", config, ajustar=True, elegir=elegir(n))
        assert informe.ajustes == vistas[-1][n].ajustes and informe.cambios and not informe.problemas
        assert informe.piezas[0].peso == vistas[-1][n].peso <= config.peso_objetivo
    suave, menos = vistas[0]
    assert suave.ajustes in [Ajustes(20, tolerancia=t) for t in TOLERANCIAS]
    assert not menos.ajustes.tolerancia and (menos.ajustes.fps < 20 or menos.ajustes.colores < 128)
    with pytest.raises(ErrorShowcase, match="No se guardó nada"):
        exportar([clip], DESTACADA, tmp_path / "nada", "c", config, ajustar=True, elegir=elegir(None))
    assert not (tmp_path / "nada").exists()
