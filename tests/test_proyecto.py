import json
import os
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QElapsedTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from steamshowcase.cli import main
from steamshowcase.interfaz.app import Ventana
from steamshowcase.motor.config import RUTA_CONFIG, cargar_config
from steamshowcase.motor.errores import ErrorShowcase
from steamshowcase.motor.exportar import guardar_png
from steamshowcase.motor.parpadeo import Ojo
from steamshowcase.motor.proyecto import (AjustesDividir, AjustesRespirar, Proyecto, abrir_proyecto,
                                          guardar_proyecto)
from steamshowcase.motor.proyecto import aplicar_preajuste, guardar_preajuste, guardar_zonas, leer_zonas
from steamshowcase.motor.respirar import CAPAS_INICIALES, General, Movimiento
from steamshowcase.motor.zonas import ancho_de_cara

CONFIG = cargar_config()


def zona(y0, y1):
    m = np.zeros((300, 200), np.uint8)
    m[y0:y1, 60:140] = 255
    return m


@pytest.fixture
def ejemplo(tmp_path):
    imagen = np.zeros((300, 200, 4), np.uint8)
    imagen[40:, 60:140] = (200, 120, 90, 255)
    imagen[100:140, 80:120, :3] = 30
    guardar_png(imagen, tmp_path / "niña 桜.png")
    ojo = Ojo(((0.4, 0.3), (0.6, 0.3)), ((0.4, 0.35), (0.6, 0.35)), (240, 200, 180))
    return Proyecto(
        tmp_path / "niña 桜.png",
        AjustesRespirar(Movimiento(duracion=1, parpadeo=True, parpadeo_momento=0.4),
                        {"personaje": zona(40, 300), "torso": zona(100, 200), "piernas": zona(250, 300)}, (ojo, Ojo())),
        None, AjustesDividir("workshop", 700, 5, 1.2, -30, -10, zona=(0.4, 0.3, 0.2, 0.1)))


def test_guardar_y_abrir_conserva_todo(ejemplo, tmp_path):
    guardar_proyecto(ejemplo, tmp_path / "p.json")
    p = abrir_proyecto(tmp_path / "p.json", CONFIG)
    assert (p.imagen, p.archivo, p.dividir) == (ejemplo.imagen, None, ejemplo.dividir)
    assert (p.respirar.movimiento, p.respirar.ojos) == (ejemplo.respirar.movimiento, ejemplo.respirar.ojos)
    assert p.respirar.zonas.keys() == ejemplo.respirar.zonas.keys()
    assert all(np.array_equal(p.respirar.zonas[n], m) for n, m in ejemplo.respirar.zonas.items())


@pytest.mark.parametrize("texto", ["no es json", "{}", '{"version": 1}', '{"version": 99}', "[]",
                                   '{"version": 1, "dividir": {"archivo": "a.gif", "expositor": "otro", "alto": 1, "separacion": 0}}'])
def test_proyecto_invalido_avisa(tmp_path, texto):
    (tmp_path / "p.json").write_text(texto, encoding="utf-8")
    with pytest.raises(ErrorShowcase):
        abrir_proyecto(tmp_path / "p.json", CONFIG)


def test_encuentra_la_imagen_junto_al_proyecto(ejemplo, tmp_path):
    guardar_proyecto(ejemplo, tmp_path / "p.json")
    otra = tmp_path / "otra carpeta"
    otra.mkdir()
    for nombre in ("p.json", ejemplo.imagen.name):
        (tmp_path / nombre).rename(otra / nombre)
    assert abrir_proyecto(otra / "p.json", CONFIG).imagen == otra / ejemplo.imagen.name


def test_export_por_cmd(ejemplo, tmp_path, capsys):
    guardar_proyecto(ejemplo, tmp_path / "p.json")
    assert main(["export", str(tmp_path / "p.json"), "--out", str(tmp_path / "s")]) == 0
    assert len(list((tmp_path / "s").glob("*_respira_workshop_[1-5].gif"))) == 5
    ejemplo.imagen.unlink()
    assert main(["export", str(tmp_path / "p.json"), "--out", str(tmp_path / "s")]) == 1
    assert "No existe" in capsys.readouterr().err


@pytest.fixture
def ventana():
    app = QApplication.instance() or QApplication([])
    v = Ventana(CONFIG)
    v.show()
    yield v
    v.hay_cambios = lambda: False
    v.close()
    app.processEvents()


def esperar(condicion):
    reloj = QElapsedTimer()
    reloj.start()
    while not condicion():
        QApplication.processEvents()
        assert reloj.elapsed() < 15000, "la ventana no terminó a tiempo"


def test_la_ventana_abre_guarda_y_exporta_igual_que_cmd(ventana, ejemplo, tmp_path):
    guardar_proyecto(ejemplo, tmp_path / "p.json")
    ventana.abrir_proyecto(tmp_path / "p.json")
    esperar(lambda: ventana._guardado is not None and not ventana.dividir.tarea and not ventana.respirar.tarea)
    assert not ventana.hay_cambios()
    assert ventana.dividir.estado == ejemplo.dividir
    assert np.array_equal(ventana.respirar.estado.zonas["torso"], ejemplo.respirar.zonas["torso"])

    ventana.dividir.carpeta.setText(str(tmp_path / "ventana"))
    ventana.dividir.exportar.click()
    esperar(lambda: not ventana.dividir.tarea)
    main(["export", str(tmp_path / "p.json"), "--out", str(tmp_path / "cmd")])
    archivos = sorted((tmp_path / "cmd").iterdir())
    assert len(archivos) == 5
    assert all(a.read_bytes() == (tmp_path / "ventana" / a.name).read_bytes() for a in archivos)

    ventana.respirar._mover(duracion=2.0)
    assert ventana.hay_cambios() and ventana.guardar() and not ventana.hay_cambios()
    assert abrir_proyecto(tmp_path / "p.json", CONFIG).respirar.movimiento.duracion == 2


def test_cerrar_con_cambios_pregunta(ventana, ejemplo, monkeypatch):
    ventana.respirar.abrir_archivo(ejemplo.imagen)
    esperar(lambda: not ventana.respirar.tarea)
    assert not ventana.hay_cambios()
    ventana.respirar._pintar("personaje", zona(100, 200))
    assert ventana.hay_cambios()
    textos = []
    monkeypatch.setattr(QMessageBox, "exec", lambda caja: textos.append(caja.text()))  # nadie elige nada
    assert not ventana.close() and "sin guardar" in textos[0]


def test_abrir_otro_proyecto_no_mezcla(ventana, ejemplo, tmp_path):
    ventana.respirar.abrir_archivo(ejemplo.imagen)
    esperar(lambda: not ventana.respirar.tarea)
    solo = Proyecto(archivo=ejemplo.imagen, dividir=AjustesDividir("destacada", 500, 0))
    guardar_proyecto(solo, tmp_path / "b.json")
    assert "respirar" not in json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    ventana.abrir_proyecto(tmp_path / "b.json")
    esperar(lambda: ventana._guardado is not None and not ventana.dividir.tarea)
    assert ventana.respirar.ruta is None and ventana.dividir.estado.alto == 500


def test_abre_proyectos_de_la_version_anterior(ejemplo, tmp_path):
    guardar_proyecto(ejemplo, tmp_path / "p.json")
    datos = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    m = datos["respirar"]["movimiento"]
    datos["version"] = 1
    m["capas"] = [c for c in m["capas"][3:] if c["clave"] != "mechones"]
    m.update(torso=9.0, piernas=2.0, cabeza=1.5, retraso_cabeza=0.2)
    (tmp_path / "v1.json").write_text(json.dumps(datos), encoding="utf-8")
    r = abrir_proyecto(tmp_path / "v1.json", CONFIG).respirar
    capas = r.movimiento.capas
    a, _ = ancho_de_cara(None, r.zonas["personaje"])
    assert [c.clave for c in capas] == [c.clave for c in CAPAS_INICIALES]
    assert (capas[0].fuerza, capas[2].fuerza, capas[2].retraso) == (pytest.approx(9 * 300 / 850 / a * 100, abs=0.1), 1.5, 0.2)


def test_preajuste_sirve_con_otra_imagen(ejemplo, tmp_path):
    fuerte = replace(ejemplo.respirar.movimiento, general=General(pelo=1.7), duracion=3.0,
                     capas=tuple(replace(c, fuerza=c.fuerza * 2) for c in CAPAS_INICIALES))
    guardar_preajuste(fuerte, tmp_path / "f.json")
    texto = (tmp_path / "f.json").read_text(encoding="utf-8")
    assert "zonas" not in texto  # nada propio de una imagen
    m = aplicar_preajuste(tmp_path / "f.json", Movimiento(), CONFIG)
    assert (m.general.pelo, m.duracion, m.capas[0].fuerza) == (1.7, 3.0, CAPAS_INICIALES[0].fuerza * 2)


def test_un_archivo_no_agrega_capas_ni_movimientos(ejemplo, tmp_path):
    ruta = tmp_path / "p.json"
    guardar_proyecto(ejemplo, ruta)
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    extra = {"clave": "capa1", "nombre": "Espada", "tipo": "objeto", "fuerza": 6.0, "retraso": 0.1}
    datos["respirar"]["movimiento"]["capas"].append(extra)
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    assert abrir_proyecto(ruta, CONFIG).respirar.movimiento.capas == CAPAS_INICIALES
    # Si esa capa está pintada, se avisa en vez de perderla al guardar.
    datos["respirar"]["zonas"]["capa1"] = datos["respirar"]["zonas"]["torso"]
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    with pytest.raises(ErrorShowcase, match="no usa"):
        abrir_proyecto(ruta, CONFIG)


@pytest.mark.parametrize("cambio", [("peso_maximo_mb", 500), ("anchos", [1500])])
def test_la_configuracion_no_pasa_los_topes_de_steam(tmp_path, cambio):
    datos = json.loads(RUTA_CONFIG.read_text(encoding="utf-8"))
    (datos["expositores"]["destacada"] if cambio[0] == "anchos" else datos)[cambio[0]] = cambio[1]
    (tmp_path / "s.json").write_text(json.dumps(datos), encoding="utf-8")
    with pytest.raises(ErrorShowcase, match="superan"):
        cargar_config(tmp_path / "s.json")


def test_las_zonas_corregidas_son_de_una_sola_imagen(ejemplo, tmp_path):
    guardar_zonas(ejemplo.respirar, ejemplo.imagen)
    copia = tmp_path / "renombrada.png"
    copia.write_bytes(ejemplo.imagen.read_bytes())
    leidas = leer_zonas(copia)
    assert np.array_equal(leidas.zonas["torso"], ejemplo.respirar.zonas["torso"])
    assert leidas.movimiento.general == General() and leidas.ojos == ejemplo.respirar.ojos
    guardar_png(np.full((300, 200, 4), 200, np.uint8), tmp_path / "otra.png")
    assert leer_zonas(tmp_path / "otra.png") is None


def test_los_tonos_y_la_linea_se_guardan_y_los_proyectos_viejos_abren_igual(ejemplo, tmp_path):
    ojo = replace(ejemplo.respirar.ojos[0], tonos=((.4, .2, 1, 2, 3), (.6, .2, 4, 5, 6)), trazo=0.6)
    ejemplo.respirar = replace(ejemplo.respirar, ojos=(ojo, Ojo()))
    ruta = tmp_path / "p.json"
    guardar_proyecto(ejemplo, ruta)
    assert abrir_proyecto(ruta, CONFIG).respirar.ojos[0] == ojo
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    for o in datos["respirar"]["ojos"]:
        del o["tonos"], o["trazo"]
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    assert abrir_proyecto(ruta, CONFIG).respirar.ojos[0] == replace(ojo, tonos=(), trazo=1.0)


@pytest.mark.parametrize("campos", [{"tonos": [[.4, .2, 1, 2]]}, {"tonos": [[.4, .2, 1, 2, 300]]}, {"tonos": [[9, .2, 1, 2, 3]]},
                                    {"tonos": 5}, {"trazo": 0}, {"trazo": "x"}])
def test_un_ojo_danado_avisa(ejemplo, tmp_path, campos):
    ruta = tmp_path / "p.json"
    guardar_proyecto(ejemplo, ruta)
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    datos["respirar"]["ojos"][0].update(campos)
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    with pytest.raises(ErrorShowcase, match="dañado"):
        abrir_proyecto(ruta, CONFIG)
