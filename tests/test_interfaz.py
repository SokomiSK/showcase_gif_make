import os
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QElapsedTimer, QEventLoop, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from steamshowcase.interfaz.app import Ventana
from steamshowcase.motor.config import cargar_config
from steamshowcase.motor.exportar import guardar_png
from steamshowcase.motor.parpadeo import Ojo, ojo_de_marcas


@pytest.fixture
def pestana(tmp_path):
    app = QApplication.instance() or QApplication([])
    ventana = Ventana(cargar_config())
    ventana.show()
    p = ventana.dividir
    ventana.pestanas.setCurrentWidget(p)
    p.carpeta.setText(str(tmp_path / "salida"))
    imagen = np.full((300, 600, 4), 255, np.uint8)
    imagen[..., 0] = np.arange(600) % 256
    guardar_png(imagen, tmp_path / "a.png")
    p.abrir_archivo(tmp_path / "a.png")
    esperar(p)
    yield p
    ventana.hay_cambios = lambda: False
    ventana.close()
    app.processEvents()


def esperar(p):
    # Se consulta cada poco: si la tarea ya terminó, su señal no volvería a llegar.
    ciclo, reloj = QEventLoop(), QElapsedTimer()
    reloj.start()
    while p.tarea:
        QTimer.singleShot(10, ciclo.quit)
        ciclo.exec()
        assert reloj.elapsed() < 30000, "la tarea no terminó a tiempo"
    QApplication.processEvents()


def test_abrir_ajusta_la_altura(pestana):
    assert pestana.medidas == (600, 300)
    assert pestana.alto.value() == 385 and pestana.exportar.isEnabled()


def test_arrastrar_mueve_y_se_deshace_de_una_vez(pestana):
    pestana._hacer_zoom(2, 100, 50)  # sin zoom no hay hacia dónde mover: la imagen llena el ancho
    pestana._registrar()
    antes = pestana.x.value()
    centro = pestana.vista.rect().center()
    QTest.mousePress(pestana.vista, Qt.MouseButton.LeftButton, pos=centro)
    for paso in (5, 10, 20):
        QTest.mouseMove(pestana.vista, centro + type(centro)(paso, 0))
    QTest.mouseRelease(pestana.vista, Qt.MouseButton.LeftButton, pos=centro)
    assert pestana.x.value() > antes
    pestana.deshacer.click()
    assert pestana.x.value() == antes
    pestana.rehacer.click()
    assert pestana.x.value() > antes


def test_zoom_mantiene_quieto_el_punto_del_cursor(pestana):
    pestana._hacer_zoom(2, 100, 50)
    e = pestana.estado
    assert (e.escala, e.x, e.y) == (2, -100, -50)


def test_cambiar_expositor_y_restablecer(pestana):
    pestana.escala.setValue(150)
    pestana.expositor.setCurrentIndex(pestana.expositor.findData("destacada"))
    assert (pestana.estado.escala, pestana.alto.value()) == (1.0, 315)
    pestana.alto.setValue(200)
    pestana.restablecer.click()
    assert pestana.alto.value() == 315


def test_exportar_con_zona(pestana, tmp_path):
    pestana._guardar_zona((0.25, 0.25, 0.1, 0.1))
    pestana.exportar.click()
    assert not pestana.ajustes.isEnabled()
    esperar(pestana)
    assert len(list((tmp_path / "salida").glob("*.png"))) == 5
    assert "Guardado" in pestana.resultado.text() and pestana.ajustes.isEnabled()


def test_archivo_invalido_avisa(pestana, tmp_path):
    (tmp_path / "malo.png").write_bytes(b"no es una imagen")
    pestana.abrir_archivo(tmp_path / "malo.png")
    esperar(pestana)
    assert "No se pudo leer" in pestana.resultado.text()
    assert pestana.ruta.name == "a.png"  # sigue abierto el anterior


def test_un_texto_largo_no_ensancha_el_panel(pestana):
    ancho = pestana.lateral.widget().minimumSizeHint().width()
    pestana.nombre.setText("nombre_larguisimo_" * 10)
    pestana.resultado.setText("ruta_larguisima_" * 10)
    QApplication.processEvents()
    assert pestana.lateral.widget().minimumSizeHint().width() == ancho


def test_la_rueda_no_cambia_un_control_sin_foco(pestana):
    pestana.abrir.setFocus()
    centro = QPointF(pestana.alto.rect().center())
    evento = QWheelEvent(centro, pestana.alto.mapToGlobal(centro), QPoint(), QPoint(0, 120),
                         Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                         Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(pestana.alto, evento)
    assert pestana.alto.value() == 385


@pytest.fixture
def respirar(pestana, tmp_path):
    ventana = pestana.window()
    r = ventana.respirar
    ventana.pestanas.setCurrentWidget(r)
    imagen = np.zeros((300, 200, 4), np.uint8)
    imagen[40:, 60:140] = (200, 120, 90, 255)
    guardar_png(imagen, tmp_path / "b.png")
    r.abrir_archivo(tmp_path / "b.png")
    esperar(r)
    return r


def clic(lienzo, x, y):
    p = lienzo._a_pantalla(x, y).toPoint()
    QTest.mouseClick(lienzo, Qt.MouseButton.LeftButton, pos=p)


def test_marcar_ojo(respirar):
    respirar.herramientas["ojo"].click()
    assert "Clic 1 de 4" in respirar.estado_ojo.text() and not respirar.vista.ver_zonas
    for x, y in ((0.6, 0.3), (0.4, 0.3), (0.5, 0.26), (0.5, 0.36)):
        clic(respirar.vista, x, y)
    respirar.herramientas["piel"].click()
    clic(respirar.vista, 0.5, 0.5)
    ojo = respirar.estado.ojos[0]
    assert ojo.completo and len(ojo.abierto) == len(ojo.cerrado) == 5
    # Los dos párpados cubren el ojo entero y van en el mismo sentido.
    for linea in (ojo.abierto, ojo.cerrado):
        assert linea[0][0] == pytest.approx(0.4, abs=0.01) and linea[-1][0] == pytest.approx(0.6, abs=0.01)


def test_arrastrar_un_punto_del_ojo(respirar):
    respirar._cambiar_ojo(ojo_de_marcas((0.4, 0.3), (0.6, 0.3), (0.5, 0.26), (0.5, 0.33), (200, 120, 90)))
    antes = respirar.estado.ojos[0]
    respirar.herramientas["ojo"].click()
    clic(respirar.vista, 0.2, 0.8)  # lejos de los puntos no cambia nada
    assert respirar.estado.ojos[0] == antes
    vista = respirar.vista
    a, b = (vista._a_pantalla(*p).toPoint() for p in (antes.abierto[2], (0.5, 0.2)))
    QTest.mousePress(vista, Qt.MouseButton.LeftButton, pos=a)
    QTest.mouseMove(vista, b)
    QTest.mouseRelease(vista, Qt.MouseButton.LeftButton, pos=b)
    ahora = respirar.estado.ojos[0]
    assert ahora.abierto[2] == pytest.approx((0.5, 0.2), abs=0.01)
    assert ahora.cerrado == antes.cerrado and ahora.piel == antes.piel
    respirar.deshacer.click()
    assert respirar.estado.ojos[0] == antes


def test_un_color_sirve_para_los_dos_ojos(respirar):
    for n, x in enumerate((0.3, 0.6)):
        respirar.ojo.setCurrentIndex(n)
        respirar._cambiar_ojo(ojo_de_marcas((x, 0.3), (x + 0.1, 0.3), (x + 0.05, 0.27), (x + 0.05, 0.33)))
    respirar._cambiar_ojo(replace(respirar.estado.ojos[1], piel=(1, 2, 3)))
    assert all(o.completo for o in respirar.estado.ojos)
    respirar._cambiar_ojo(replace(respirar.estado.ojos[1], piel=(4, 5, 6)))
    assert [o.piel for o in respirar.estado.ojos] == [(1, 2, 3), (4, 5, 6)]


def test_animar_y_enviar_a_dividir(respirar, pestana):
    respirar.controles["duracion"][0].setValue(5)  # 1 segundo
    respirar.animacion.click()
    esperar(respirar)
    assert respirar.vista.generar(0.5).shape[2] == 4
    respirar.boton_enviar.click()
    esperar(respirar)
    esperar(pestana)
    assert respirar.window().pestanas.currentWidget() is pestana
    assert pestana.clip.cantidad == 25 and pestana.clip.ancho == 200  # copia para mirar; al exportar se dibuja a 770
    pestana.exportar.click()
    esperar(pestana)
    assert "Guardado" in pestana.resultado.text(), pestana.resultado.text()


def test_los_mensajes_siempre_se_ven(respirar):
    respirar._mostrar_fallo("algo falló")
    assert not respirar.lateral.isAncestorOf(respirar.resultado)


def test_el_parpadeo_usa_el_color_que_se_elige(respirar):
    puntos = ((0.4, 0.3), (0.5, 0.28), (0.6, 0.3)), ((0.4, 0.34), (0.5, 0.35), (0.6, 0.34))
    respirar._cambiar_ojo(Ojo(*puntos))
    assert not respirar.estado.ojos[0].completo and "Falta el color" in respirar.estado_ojo.text()
    respirar.herramientas["piel"].click()
    clic(respirar.vista, 0.5, 0.5)
    assert respirar.estado.ojos[0] == Ojo(*puntos, (200, 120, 90))
    assert respirar.estado.movimiento.parpadeo and respirar.estado_ojo.text().startswith("Listo.")


def test_corregir_al_personaje_tambien_corrige_lo_que_se_mueve(respirar):
    antes = respirar.estado.zonas
    assert antes["personaje"][150, 100] and antes["torso"][150, 100]  # sin cara, se mueve la figura entera
    respirar.herramientas["pincel"].click()
    respirar.quitar.setChecked(True)
    clic(respirar.vista, 0.5, 0.5)
    assert not respirar.estado.zonas["personaje"][150, 100] and not respirar.estado.zonas["torso"][150, 100]
    respirar.quitar.setChecked(False)
    respirar.herramientas["poligono"].click()
    for x, y in ((0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)):
        clic(respirar.vista, x, y)
    QTest.keyClick(respirar.vista, Qt.Key.Key_Return)
    assert respirar.estado.zonas["personaje"][150, 100] and respirar.estado.zonas["torso"][150, 100]
    respirar.deshacer.click()
    respirar.deshacer.click()
    assert all(np.array_equal(respirar.estado.zonas[n], z) for n, z in antes.items())


def test_sin_seleccion_avisa_que_queda_quieta(respirar):
    respirar.animacion.click()
    esperar(respirar)
    m = respirar.estado.movimiento
    assert respirar.vista.aviso == ""
    assert not np.array_equal(respirar.vista.generar(0), respirar.vista.generar(m.duracion / 2))
    respirar.vaciar.click()
    esperar(respirar)
    assert "personaje" in respirar._aviso()


def test_la_version_light_no_tiene_capas(respirar):
    paginas = [respirar.paginas.tabText(i) for i in range(respirar.paginas.count())]
    assert paginas == ["Pintar", "General", "Parpadeo"]
    assert not any("capa" in b.text().lower() for b in respirar.findChildren(QPushButton))
