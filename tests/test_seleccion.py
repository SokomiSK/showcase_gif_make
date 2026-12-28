import json
import os
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from steamshowcase.motor import caras, proyecto
from steamshowcase.motor.config import cargar_config
from steamshowcase.motor.errores import ErrorShowcase
from steamshowcase.motor.exportar import guardar_png
from steamshowcase.motor.mascara import completar_figura
from steamshowcase.motor.medios import leer_imagen
from steamshowcase.motor.zonas import CARA, PROPONIBLES, cara_de_zona, proponer
from test_interfaz import esperar, pestana  # noqa: F401

EJEMPLO = proyecto.RAIZ / "proyectos/natural.json"


@pytest.fixture(scope="module")
def natural():
    if not EJEMPLO.is_file():
        pytest.skip("el ejemplo Natural no se incluye en el repositorio")
    # Se hizo con otras capas y aquí no se abre como proyecto. Solo interesan sus máscaras.
    datos = json.loads(EJEMPLO.read_text(encoding="utf-8"))["respirar"]
    zonas, ojos = datos["zonas"], proyecto._leer_ojos(datos["ojos"])
    return {n: proyecto._texto_a_mascara(zonas[n]) for n in ("personaje", CARA)} | {"ojos": ojos}, leer_imagen(EJEMPLO.with_suffix(".png"))


# --- Motor ---

# Trazadas a pulso sobre el ejemplo Natural: sobre los ojos, bajo los ojos y de la frente al mentón.
LINEAS = (((0.425, 0.228), (0.675, 0.202)),
          ((0.425, 0.256), (0.675, 0.228)),
          ((0.543, 0.19), (0.573, 0.313)))


def dibujo(giro=0):
    """Un busto simple con dos ojos y flequillo oscuro, y las tres líneas que le corresponden."""
    rgb = np.full((400, 400, 3), (90, 140, 200), np.uint8)
    cv2.ellipse(rgb, (200, 190), (130, 145), 0, 0, 360, (60, 40, 50), -1)  # el pelo de atrás
    cv2.rectangle(rgb, (90, 325), (310, 399), (170, 40, 50), -1)
    cv2.ellipse(rgb, (200, 210), (90, 110), 0, 0, 360, (250, 215, 190), -1)
    cv2.ellipse(rgb, (200, 120), (100, 45), 0, 0, 360, (60, 40, 50), -1)
    for x in (160, 240):
        cv2.ellipse(rgb, (x, 212), (22, 18), 0, 0, 360, (250, 250, 250), -1)
        cv2.circle(rgb, (x, 214), 12, (60, 60, 160), -1)
        cv2.ellipse(rgb, (x, 212), (22, 18), 0, 180, 360, (30, 20, 30), 5)
    m = cv2.getRotationMatrix2D((200, 200), giro, 1)
    rgb = cv2.warpAffine(rgb, m, (400, 400), borderMode=cv2.BORDER_REPLICATE)
    lineas = [((115, 187), (285, 187)), ((115, 236), (285, 236)), ((200, 150), (200, 318))]
    lineas = [tuple(tuple((m @ (x, y, 1)) / 400) for x, y in l) for l in lineas]
    return np.dstack([rgb, np.full((400, 400), 255, np.uint8)]), lineas, m


@pytest.mark.parametrize("giro", [0, 25, -30])
def test_las_tres_lineas_ubican_la_cara_y_los_ojos(giro):
    imagen, lineas, m = dibujo(giro)
    cara = caras.cara_de_lineas(imagen, lineas)
    centro = m @ (200, 210, 1)
    assert np.hypot((cara.x + cara.ancho / 2) * 400 - centro[0], (cara.y + cara.alto / 2) * 400 - centro[1]) < 45
    assert 130 < cara.ancho * 400 < 260 and len(cara.ojos) == 2
    for ojo, x in zip(cara.ojos, (160, 240)):
        medio = np.mean([*ojo.abierto, *ojo.cerrado], 0) * 400
        assert np.hypot(*(medio - m @ (x, 212, 1))) < 12
        ancho = np.linalg.norm(np.subtract(ojo.abierto[0], ojo.abierto[-1])) * 400
        assert 30 < ancho < 62


def test_da_igual_el_orden_y_el_sentido_de_las_lineas():
    imagen, (arriba, abajo, vertical), _ = dibujo(15)
    derecho = caras.cara_de_lineas(imagen, (arriba, abajo, vertical))
    assert caras.cara_de_lineas(imagen, (vertical[::-1], abajo[::-1], arriba)) == derecho


@pytest.mark.parametrize("lineas", [
    [((.3, .4), (.7, .4)), ((.3, .5), (.7, .5)), ((.5, .5), (.5, .505))],
    [((.3, .4), (.7, .4)), ((.3, .5), (.7, .5)), ((.3, .6), (.7, .6))]])
def test_lineas_que_no_sirven_avisan(lineas):
    with pytest.raises(ErrorShowcase, match="línea"):
        caras.cara_de_lineas(dibujo()[0], lineas)


def test_las_lineas_en_el_ejemplo_natural(natural):
    hechas, imagen = natural
    cara = caras.cara_de_lineas(imagen, LINEAS)
    zonas = proponer(imagen, cara)
    alto, ancho = imagen.shape[:2]
    a_mano, figura = hechas["personaje"] > 0, zonas["personaje"] > 0
    assert (figura & a_mano).sum() / (figura | a_mano).sum() > 0.86
    assert {CARA, "cabeza", "torso"} <= set(zonas) <= set(PROPONIBLES)
    for ojo, hecho in zip(cara.ojos, hechas["ojos"], strict=True):
        medio, real = (np.mean([*o.abierto, *o.cerrado], 0) * (ancho, alto) for o in (ojo, hecho))
        assert np.hypot(*(medio - real)) < 0.06 * cara.ancho * ancho


def test_la_cara_se_recupera_de_su_zona():
    imagen, lineas, _ = dibujo()
    cara = caras.cara_de_lineas(imagen, lineas)
    otra = cara_de_zona(proponer(imagen, cara)[CARA])
    assert [otra.x, otra.y, otra.ancho, otra.alto] == pytest.approx([cara.x, cara.y, cara.ancho, cara.alto], abs=0.05)


def test_se_agregan_piezas_enteras_pero_no_el_fondo():
    rgb = np.full((300, 300, 3), (60, 120, 90), np.uint8)
    figura = np.zeros((300, 300), np.uint8)
    cv2.rectangle(rgb, (100, 100), (200, 299), (200, 60, 60), -1)
    cv2.rectangle(figura, (100, 100), (200, 299), 1, -1)
    cv2.rectangle(rgb, (110, 60), (150, 99), (30, 30, 40), -1)  # un lazo que toca la cabeza
    pelo = np.zeros_like(figura)
    pelo[65:100, 112:149] = 1  # casi todo el lazo se parece al pelo
    pelo[20:60, 20:60] = 1  # y también un trozo del fondo
    final = completar_figura(rgb, figura > 0, pelo > 0, 60)
    assert final[62:98, 113:147].all() and final[250, 150]
    assert not final[30, 40] and not final[200, 40]


# --- Ventana ---

@pytest.fixture
def respirar(pestana, tmp_path):  # noqa: F811
    r = pestana.window().respirar
    pestana.window().pestanas.setCurrentWidget(r)
    imagen = np.zeros((300, 200, 4), np.uint8)
    imagen[40:, 60:140] = (200, 120, 90, 255)
    guardar_png(imagen, tmp_path / "b.png")
    r.abrir_archivo(tmp_path / "b.png")
    esperar(r)
    return r


def test_seleccionar_de_nuevo_rehace_lo_automatico_y_se_deshace(respirar, tmp_path):
    automatica = respirar.estado.zonas["personaje"]
    retocada = np.zeros((300, 200), np.uint8)
    retocada[100:150, 80:120] = 255
    respirar._pintar("personaje", retocada)
    respirar.abrir_archivo(tmp_path / "a.png")
    esperar(respirar)
    respirar.abrir_archivo(tmp_path / "b.png")
    esperar(respirar)
    assert np.array_equal(respirar.estado.zonas["personaje"], retocada)
    assert "Seleccionar de nuevo" in respirar.resultado.text()
    respirar.de_nuevo.click()
    esperar(respirar)
    assert np.array_equal(respirar.estado.zonas["personaje"], automatica)
    respirar.deshacer.click()
    assert np.array_equal(respirar.estado.zonas["personaje"], retocada)


def arrastrar(vista, desde, hasta):
    a, b = (vista._a_pantalla(*p).toPoint() for p in (desde, hasta))
    QTest.mousePress(vista, Qt.MouseButton.LeftButton, pos=a)
    QTest.mouseMove(vista, b)
    QTest.mouseRelease(vista, Qt.MouseButton.LeftButton, pos=b)


def test_al_abrir_se_piden_las_lineas_y_con_ellas_sale_todo(respirar, tmp_path):
    imagen, lineas, _ = dibujo()
    guardar_png(imagen, tmp_path / "cara.png")
    respirar.abrir_archivo(tmp_path / "cara.png")
    esperar(respirar)
    vista = respirar.vista
    assert respirar.herramienta == vista.herramienta == "lineas" and CARA not in respirar.estado.zonas
    arrastrar(vista, (0.5, 0.5), (0.5, 0.501))  # un clic suelto no es una línea
    assert not vista.lineas
    for a, b in lineas:
        arrastrar(vista, a, b)
    esperar(respirar)
    assert {CARA, "cabeza", "torso"} <= set(respirar.estado.zonas)
    antes = respirar.estado
    assert all(o.marcado for o in antes.ojos)
    # La selección corregida y el color de piel no se pierden al mover una línea.
    figura = antes.zonas["personaje"].copy()
    figura[380:] = 0
    respirar._pintar("personaje", figura)
    respirar._cambiar_ojo(replace(antes.ojos[0], piel=(250, 215, 190)))
    respirar.herramientas["pincel"].click()
    respirar.herramientas["lineas"].click()
    arrastrar(vista, vista.lineas[1][0], (0.29, 0.62))
    esperar(respirar)
    ahora = respirar.estado
    assert np.array_equal(ahora.zonas["personaje"], figura) and not ahora.zonas["torso"][380:].any()
    assert ahora.ojos != antes.ojos and all(o.piel == (250, 215, 190) for o in ahora.ojos) and ahora.movimiento.parpadeo
    # Pulsar otra vez el botón las borra. Lo demás queda como estaba.
    respirar.herramientas["lineas"].click()
    assert not vista.lineas and respirar.herramienta == "lineas"
    assert respirar.estado is ahora


def test_abre_lo_guardado_con_el_modo_preciso(respirar, tmp_path):
    figura = np.zeros((300, 200), np.uint8)
    figura[50:200, 70:130] = 255
    respirar._pintar("personaje", figura)
    respirar._recordar_zonas()
    archivo = next((tmp_path / "_zonas").glob("*.json"))
    p = proyecto.Proyecto(respirar.ruta, respirar.estado)
    proyecto.guardar_proyecto(p, tmp_path / "p.json")
    vieja = {"modo": "preciso", "umbral": 77, "punto": [0.2, 0.5]}
    for ruta in (archivo, tmp_path / "p.json"):
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        datos.get("respirar", datos)["seleccion"] = vieja
        ruta.write_text(json.dumps(datos), encoding="utf-8")
    abierto = proyecto.abrir_proyecto(tmp_path / "p.json", cargar_config()).respirar
    for estado in (abierto, proyecto.leer_zonas(respirar.ruta)):
        assert np.array_equal(estado.zonas["personaje"], figura)
