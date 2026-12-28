import numpy as np
import pytest

from steamshowcase.cli import main
from steamshowcase.motor.config import cargar_config
from steamshowcase.motor.dividir import Corte, componer, crear_tira_alta, dividir, dividir_y_exportar
from steamshowcase.motor.errores import ErrorShowcase
from steamshowcase.motor.exportar import guardar_png
from steamshowcase.motor.inspeccion import inspeccionar
from steamshowcase.motor.medios import Clip

CONFIG = cargar_config()
WORKSHOP = CONFIG.expositores["workshop"]


def regla(ancho=770, alto=60, cantidad=1):
    """Imagen cuyo color indica la columna, para saber de dónde salió cada píxel."""
    f = np.full((cantidad, alto, ancho, 4), 255, np.uint8)
    f[..., 0] = np.arange(ancho) % 256
    f[..., 1] = np.arange(ancho) // 256
    f[..., 2] = np.arange(cantidad)[:, None, None] * 10
    return Clip(f, 25)


def test_lienzo_de_workshop_mide_770():
    corte = Corte(WORKSHOP, 60, 5)
    assert corte.ancho == 770
    assert corte.tramos == [(0, 150), (155, 305), (310, 460), (465, 615), (620, 770)]


def test_se_descartan_los_pixeles_de_la_separacion():
    corte = Corte(WORKSHOP, 60, 5)
    piezas = dividir(componer(regla(), corte), corte)
    columnas = [p.fotogramas[0, 0, :, 0].astype(int) + 256 * p.fotogramas[0, 0, :, 1].astype(int) for p in piezas]
    assert [(c[0], c[-1]) for c in columnas] == [(0, 149), (155, 304), (310, 459), (465, 614), (620, 769)]


def test_mover_y_recortar_deja_transparente_lo_no_cubierto():
    lienzo = componer(regla(), Corte(WORKSHOP, 100, 5, x=30, y=20)).fotogramas[0]
    assert lienzo[20, 30, 0] == 0 and lienzo[20, 31, 0] == 1
    assert not lienzo[:20, :, 3].any() and not lienzo[80:, :, 3].any() and not lienzo[:, :30, 3].any()


def test_escala_agranda_sin_deformar():
    lienzo = componer(regla(alto=50), Corte(WORKSHOP, 200, 5, escala=2.0)).fotogramas[0]
    assert (lienzo[..., 3] > 0).any(1).sum() == 100


def test_imagen_fuera_del_lienzo_avisa():
    with pytest.raises(ErrorShowcase, match="fuera"):
        componer(regla(), Corte(WORKSHOP, 60, 5, x=900))


@pytest.mark.parametrize("clave", CONFIG.expositores)
def test_piezas_con_mismos_tiempos_y_anchos(tmp_path, clave):
    expositor = CONFIG.expositores[clave]
    clip = regla(cantidad=8)
    clip.fotogramas[:, :, :400] = clip.fotogramas[0, :, :400]  # un lado quieto
    informe = dividir_y_exportar(clip, Corte(expositor, 70, expositor.separacion), tmp_path, "a",
                                 CONFIG, mp4=True, prioridad=(10, 10, 20, 20))
    assert not informe.problemas
    assert tuple(p.ancho for p in informe.piezas) == expositor.anchos
    assert {p.tiempos for p in informe.piezas} == {(4,) * 8}
    assert all(p.peso < CONFIG.peso_maximo for p in informe.piezas)
    assert (tmp_path / "a.mp4").is_file()


def test_tira_alta_cambia_solo_el_ultimo_byte_de_la_copia(tmp_path):
    informe = dividir_y_exportar(regla(cantidad=4), Corte(WORKSHOP, 200, 5), tmp_path, "a",
                                 CONFIG, tira_alta=True)
    normales, altas = informe.rutas[:5], informe.rutas[5:]
    for normal, alta in zip(normales, altas, strict=True):
        a, b = normal.read_bytes(), alta.read_bytes()
        assert a[-1] == 0x3B and b[-1] == 0x21 and a[:-1] == b[:-1]
        assert inspeccionar(alta).tiempos == inspeccionar(normal).tiempos
    with pytest.raises(ErrorShowcase, match="3B"):
        crear_tira_alta(altas[0])


def test_split_por_cmd(tmp_path):
    origen = tmp_path / "fuente.png"
    guardar_png(regla(400, 300).fotogramas[0], origen)
    assert main(["split", str(origen), "--out", str(tmp_path / "s"), "--x", "-20", "--escala", "1.2"]) == 0
    assert len(list((tmp_path / "s").glob("fuente_workshop_[1-5].png"))) == 5
    assert main(["split", str(origen), "--out", str(tmp_path / "i"), "--expositor", "ilustraciones",
                 "--alto", "300"]) == 0
    anchos = [inspeccionar(tmp_path / "i" / f"fuente_ilustraciones_{n}.png").ancho for n in (1, 2)]
    assert anchos == [506, 100]


def test_llenar_no_deja_margenes():
    from steamshowcase.motor.dividir import llenar
    from steamshowcase.motor.proyecto import AjustesDividir
    for medidas, x, y, escala in (((600, 848), 15, 0, 0.8), ((300, 900), 200, 50, 1), ((1200, 500), -900, -900, 1.5)):
        corte = AjustesDividir("destacada", 890, 0, escala, x, y).corte(CONFIG)
        lleno = llenar(corte, medidas)
        alto = medidas[1] * lleno.ancho_imagen / medidas[0]
        assert lleno.ancho_imagen >= 630 and lleno.x <= 0 and lleno.y <= 0
        assert lleno.x + lleno.ancho_imagen >= 630 and lleno.y + alto >= lleno.alto - 1
