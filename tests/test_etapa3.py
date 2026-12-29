from dataclasses import replace

import cv2
import numpy as np
import pytest

from steamshowcase.motor.errores import ErrorShowcase
from steamshowcase.motor.mascara import afinar_borde, huecos_del_fondo, proponer_personaje, rellenar_fondo
from steamshowcase.motor.parpadeo import Ojo, cierre, ojo_de_marcas
from steamshowcase.motor.respirar import (BALANCEO, CAPAS_INICIALES, GIRO, PELO, PREAJUSTES, SUBE, Animador, Capa,
                                          General, Movimiento, _sumar)

ALTO, ANCHO = 425, 300
TIPOS = (SUBE, BALANCEO, GIRO, PELO)


def zona(x0, y0, x1, y1):
    m = np.zeros((ALTO, ANCHO), np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


PERSONAJE = zona(100, 40, 200, 425)
ZONAS = {"torso": zona(100, 170, 200, 320), "cabeza": zona(110, 60, 190, 170),
         "pelo": zona(100, 40, 200, 80) | zona(100, 40, 112, 200)}


def capa_de(clave, tipo):
    """Una capa suelta con los valores iniciales de su tipo."""
    return replace(next(c for c in CAPAS_INICIALES if c.tipo == tipo), clave=clave)


def con(**cambios):
    """Movimiento inicial con cambios en algunas capas."""
    return Movimiento(capas=tuple(replace(c, **cambios.get(c.clave, {})) for c in CAPAS_INICIALES))


def muneco(transparente=False):
    imagen = np.full((ALTO, ANCHO, 4), (30, 60, 200, 255), np.uint8)
    textura = np.random.default_rng(2).integers(90, 250, (ALTO, ANCHO, 3), np.uint8)
    dentro = PERSONAJE > 0
    imagen[dentro, :3] = cv2.GaussianBlur(textura, (0, 0), 3)[dentro]
    imagen[dentro, 2] = 0  # sin azul, para distinguirlo del fondo
    if transparente:
        imagen[~dentro] = 0
    return imagen


@pytest.mark.parametrize("duracion,ciclos", [(1.5, 1), (4, 1), (6.4, 2), (8, 2)])
def test_el_bucle_empalma(duracion, ciclos):
    m = Movimiento(duracion=duracion, parpadeo=True, parpadeo_momento=duracion - 0.1)
    a = Animador(muneco(), PERSONAJE, ZONAS,
                 (Ojo(((.4, .25), (.5, .24)), ((.4, .28), (.5, .28)), (250, 200, 180)),))
    assert m.ciclos == ciclos
    assert np.array_equal(a.fotograma(0, m), a.fotograma(1, m))
    # El paso del último al primero no puede ser mayor que los pasos normales.
    sin = replace(m, parpadeo=False)
    f = a.animar(sin).fotogramas.astype(int)
    pasos = [np.abs(f[i] - f[i - 1]).mean() for i in range(len(f))]
    assert pasos[0] <= max(pasos[1:]) * 1.05


def test_intensidades_y_cadera_quieta():
    a = Animador(muneco(), PERSONAJE, {"torso": ZONAS["torso"]})
    _, dy = a.desplazamiento(0.5, Movimiento())
    assert dy[180, 150] == pytest.approx(-0.03 * a.a)  # 3 % del ancho de la cara
    assert dy[100, 150] == dy[180, 150]  # la cabeza acompaña a los hombros
    assert dy[320:].max() == dy[320:].min() == 0
    assert (np.diff(dy[170:320, 150]) >= 0).all()


def test_la_cabeza_gira_con_retraso():
    a = Animador(muneco(), PERSONAJE, {"cabeza": ZONAS["cabeza"]})
    m = con(cabeza={"retraso": 0.1})
    assert np.abs(a.desplazamiento(0.35, m)[0]).max() < 1e-3
    assert np.abs(a.desplazamiento(0.6, m)[0]).max() > 0.5


def test_la_punta_se_mueve_mas_que_la_raiz():
    trenza = zona(100, 200, 120, 400)
    figura = PERSONAJE & ~zona(120, 260, 200, 425) & ~zona(0, 400, 300, 425)
    a = Animador(muneco(), figura, {"pelo": trenza & ~zona(0, 0, 300, 260)})
    dx = np.max([np.abs(movido(a, Movimiento(), t)[0]) for t in np.linspace(0, 1, 12)], 0)
    assert dx[390, 110] > 4 * dx[270, 110] and dx[390, 110] > 0.8


def test_el_fondo_no_muestra_contorno_duplicado():
    a = Animador(muneco(), PERSONAJE, ZONAS)
    m = con(torso={"fuerza": 20}, cabeza={"fuerza": 3})
    for t in (0.25, 0.5, 0.75):
        f = a.fotograma(t, m)
        # Lejos del borde movido, todo lo que asoma tiene que ser azul de fondo.
        assert np.abs(f[:20].astype(int) - (30, 60, 200, 255)).max() <= 1
        assert np.abs(f[:, :80].astype(int) - (30, 60, 200, 255)).max() <= 1
    assert np.abs(rellenar_fondo(muneco()[..., :3], PERSONAJE, 12, 2).astype(int) - (30, 60, 200)).max() <= 4


def test_png_transparente_usa_su_alfa():
    imagen = muneco(transparente=True)
    assert np.array_equal(proponer_personaje(imagen), PERSONAJE)
    f = Animador(imagen, PERSONAJE, ZONAS).fotograma(0.5, Movimiento())
    assert not f[:, :80, 3].any() and (f[200:400, 115:185, 3] == 255).all()


def test_grabcut_encuentra_al_personaje():
    propuesta, real = proponer_personaje(muneco()) > 0, PERSONAJE > 0
    assert (propuesta & real).sum() / (propuesta | real).sum() > 0.95


def test_parpadeo_en_su_momento():
    assert cierre(1.0, 1.0, 0.2, 4) == 0 and cierre(1.09, 1.0, 0.2, 4) == 1 and cierre(1.3, 1.0, 0.2, 4) == 0
    assert cierre(0.0, 3.9, 0.22, 4) == 1  # cruza el final del bucle
    ojo = Ojo(((.4, .25), (.5, .23), (.6, .25)), ((.4, .29), (.5, .30), (.6, .29)), (250, 200, 180))
    a = Animador(muneco(), PERSONAJE, {}, (ojo,))
    m = Movimiento(parpadeo=True, parpadeo_momento=1.0, parpadeo_dura=0.2)
    centro = (slice(int(.255 * ALTO), int(.275 * ALTO)), slice(140, 160))
    assert np.abs(a.fotograma(1.09 / 4, m)[centro][..., :3].astype(int) - (250, 200, 180)).max() <= 2
    assert np.array_equal(a.fotograma(0.6, m), a.fotograma(0.1, m))


def test_mascara_vacia_avisa():
    with pytest.raises(ErrorShowcase, match="vacía"):
        Animador(muneco(), PERSONAJE * 0, {})


def test_piernas_balancean_con_los_pies_apoyados():
    a = Animador(muneco(), PERSONAJE, {"piernas": zona(100, 300, 200, 425)})
    m = Movimiento()
    dx, _ = a.desplazamiento(0.5, m)
    assert dx[300, 150] == pytest.approx(0.015 * a.a, rel=0.01)
    assert dx[100, 150] == pytest.approx(dx[300, 150], rel=0.01)  # el cuerpo acompaña a la cadera
    assert np.abs(dx[410:]).max() == 0
    assert np.array_equal(a.fotograma(0, m), a.fotograma(1, m))


def recorrido(a, m):
    d = np.array([a.desplazamiento(t, m) for t in np.linspace(0, 1, 24, endpoint=False)])
    return np.ptp(d, axis=0)  # cuánto viaja cada píxel en x y en y


def test_capas_de_pelo_independientes_y_unidas():
    figura = zona(100, 40, 200, 200) | zona(100, 200, 130, 400)
    zonas = {"a": zona(100, 200, 130, 300), "b": zona(100, 300, 130, 400)}
    capas = (Capa("a", "Arriba", PELO, 10, 0.1), Capa("b", "Abajo", PELO, 10, 0.1))
    a = Animador(muneco(), figura, zonas, capas=capas)
    r = recorrido(a, Movimiento(capas=capas))[0]
    # La capa de abajo continúa el movimiento de la de arriba, sin volver a empezar de cero.
    assert r[290, 115] == pytest.approx(r[310, 115], rel=0.15)
    assert r[390, 115] > r[250, 115] > r[215, 115]
    quieta = recorrido(a, Movimiento(capas=(capas[0], replace(capas[1], fuerza=0))))[0]
    assert quieta[390, 115] < 0.05 and quieta[250, 115] > 2


@pytest.mark.parametrize("tipo", TIPOS)
def test_todos_los_movimientos_empalman(tipo):
    capas = (capa_de("z", tipo),)
    a = Animador(muneco(), PERSONAJE, {"z": zona(100, 150, 200, 300)}, capas=capas)
    m = Movimiento(capas=capas)
    assert np.array_equal(a.fotograma(0, m), a.fotograma(1, m))
    m = Movimiento(capas=tuple(replace(c, recortada=False) for c in capas))
    a = Animador(muneco(), PERSONAJE, {"z": zona(100, 150, 200, 300)}, capas=m.capas)
    assert recorrido(a, m).max() > 0.5  # y de verdad se mueve


def test_dos_cabezas_giran_por_separado():
    figura = zona(20, 200, 280, 400) | zona(30, 60, 110, 200) | zona(190, 60, 270, 200)
    capas = (Capa("a", "A", GIRO, 3, 0), Capa("b", "B", GIRO, 0, 0))
    a = Animador(muneco(), figura, {"a": zona(30, 60, 110, 190), "b": zona(190, 60, 270, 190)}, capas=capas)
    r = recorrido(a, Movimiento(capas=capas))[0]
    assert r[70, 70] > 5 and r[70, 230] < 0.05


def test_la_sombra_del_png_se_conserva_quieta():
    imagen = muneco(transparente=True)
    imagen[390:415, 210:280] = (0, 0, 0, 90)
    a = Animador(imagen, proponer_personaje(imagen), {"torso": PERSONAJE})
    m = con(torso={"fuerza": 10})
    for t in (0, 0.25, 0.75):
        assert (a.fotograma(t, m)[395:410, 220:270] == (0, 0, 0, 90)).all()


def test_fondo_blanco_se_separa_exacto():
    imagen = muneco()
    imagen[PERSONAJE == 0] = 255
    imagen[100:110, 140:150] = 255  # un ojo blanco sigue siendo parte de la figura
    imagen[200:203, 200:260] = (150, 150, 150, 255)  # una garra fina
    figura = proponer_personaje(imagen) > 0
    assert np.array_equal(figura, (PERSONAJE | zona(200, 200, 260, 203)) > 0)


def test_las_puntas_del_flequillo_se_mueven_aunque_toquen_la_cara():
    # El pelo cubre la cabeza y termina sobre la cara: la punta no es la raíz.
    pelo = zona(100, 40, 200, 130)
    capas = (capa_de("cabeza", GIRO), Capa("p", "Pelo", PELO, 10, 0))
    capas = (replace(capas[0], fuerza=0), capas[1])  # sin recortar, para medir el campo
    a = Animador(muneco(), PERSONAJE, {"cabeza": zona(100, 40, 200, 180), "p": pelo}, capas=capas)
    r = np.hypot(*recorrido(a, Movimiento(capas=capas)))
    assert r[122, 105:195].mean() > 2 * r[60:75, 140:160].mean()


def test_la_onda_viaja_hacia_la_punta():
    trenza = zona(100, 200, 125, 420)
    capas = (Capa("t", "Trenza", PELO, 12, 0),)
    a = Animador(muneco(), zona(100, 40, 200, 200) | trenza, {"t": trenza}, capas=capas)
    m = Movimiento(capas=capas)
    dx = np.array([a.desplazamiento(t, m)[0][[270, 400], 112] for t in np.linspace(0, 1, 100, endpoint=False)])
    fases = np.angle(np.fft.fft(dx, axis=0)[1])
    atraso = (fases[0] - fases[1]) % (2 * np.pi)
    assert 0.5 < atraso < 3.5  # la punta repite lo que hizo el medio, más tarde


def cara_con_flequillo():
    """Piel lisa con un ojo negro y un mechón azul que pasa a su lado."""
    imagen = np.full((ALTO, ANCHO, 4), (40, 120, 60, 255), np.uint8)
    imagen[PERSONAJE > 0, :3] = (240, 200, 170)
    imagen[150:165, 160:180, :3] = 10
    mechon = zona(130, 40, 155, 220)
    imagen[mechon > 0, :3] = (40, 60, 200)
    return imagen, mechon


def test_pelo_recortado_no_deforma_la_cara():
    imagen, mechon = cara_con_flequillo()
    pintado = cv2.dilate(mechon, np.ones((9, 9), np.uint8))  # pintado con descuido
    capas = (Capa("p", "Pelo", PELO, 14, 0, recortada=True),)
    a = Animador(imagen, PERSONAJE, {"p": pintado}, capas=capas)
    m = Movimiento(capas=capas)
    puntas = []
    for t in np.linspace(0, 1, 20, endpoint=False):
        f = a.fotograma(t, m).astype(int)
        assert np.abs(f[148:167, 168:184] - imagen[148:167, 168:184]).max() <= 2  # el ojo no se mueve
        azul = f[210, :, 2] > 185
        puntas.append(np.flatnonzero(azul[100:200]).mean())
        # Donde había pelo aparece piel, nunca un hueco verde del fondo ni un rastro azul lejano.
        assert (f[100:200, 104:196, 1] - f[100:200, 104:196, 0]).max() < 40
    assert np.ptp(puntas) > 4


def test_punta_sin_pintar_no_se_desprende():
    imagen, mechon = cara_con_flequillo()
    pintado = mechon.copy()
    pintado[180:] = 0  # la punta quedó afuera
    capas = (Capa("p", "Pelo", PELO, 14, 0, recortada=True),)
    a = Animador(imagen, PERSONAJE, {"p": pintado}, capas=capas)
    m = Movimiento(capas=capas)
    for t in np.linspace(0, 1, 20, endpoint=False):
        azul = a.fotograma(t, m)[..., 2] > 185
        centros = [np.flatnonzero(azul[y, 100:200]).mean() for y in range(165, 195)]
        assert np.abs(np.diff(centros)).max() < 0.3 * 14 * a.a / 100  # respecto de cuánto se mueve


def test_todo_se_mueve_en_armonia():
    """Cada parte llega a su extremo casi al mismo tiempo que los hombros, y hacia el mismo lado."""
    torso, colgante = zona(110, 170, 190, 300), zona(60, 60, 90, 220)
    capas = (capa_de("t", SUBE), capa_de("p", PELO))
    a = Animador(muneco(), PERSONAJE | colgante, {"t": torso, "p": colgante}, capas=capas)
    m = Movimiento(capas=capas)
    tiempos = np.linspace(0, 1, 40, endpoint=False)
    subida = -np.array([a.desplazamiento(t, m)[1][180, 150] for t in tiempos])
    solo = Movimiento(capas=capas[1:])
    (cuadro, _, pilas), = a._delante
    lado = [dx_de(pilas, a._factores(t, solo), cuadro, a)[200, 75] for t in tiempos]
    atraso = (np.argmax(lado) - np.argmax(subida)) / 40 % 1
    assert 0 <= atraso <= 0.3 and max(lado) > 0.5


def dx_de(pilas, factores, cuadro, a):
    completo = np.zeros((a.alto, a.ancho), np.float32)
    completo[cuadro] = _sumar(pilas, factores, completo[cuadro].shape)[0]
    return completo


# --- Reglas del motor para cualquier ilustración ---

def con_cara(escala=1):
    """Muñeco con cara marcada, dos mechones sueltos y flequillo pintado de más, sobre la cara."""
    zonas = {**ZONAS, "cara": zona(115, 80, 185, 160),
             "pelo": zona(100, 40, 200, 100) | zona(100, 40, 114, 260) | zona(186, 40, 200, 260)}
    return muneco(), PERSONAJE, zonas


def movido(a, m, t):
    """Desplazamiento final en cada píxel, con las capas recortadas incluidas."""
    dx, dy = (d.copy() for d in a.desplazamiento(t, m))
    for cuadro, pixeles, pilas in a._delante:
        sx, sy = _sumar(pilas, a._factores(t, m), dx[cuadro].shape)
        hay = pixeles[cuadro][..., 3] > 8
        dx[cuadro] += sx * hay
        dy[cuadro] += sy * hay
    return dx, dy


@pytest.mark.parametrize("pelo", [1.0, 2.0])
def test_la_cara_es_rigida(pelo):
    a = Animador(*con_cara())
    m = Movimiento(general=General(pelo=pelo))
    y, x = np.nonzero(con_cara()[2]["cara"])
    antes = np.c_[x, y].astype(float)
    for t in np.linspace(0, 1, 12, endpoint=False):
        dx, dy = movido(a, m, t)
        despues = antes + np.c_[dx[y, x], dy[y, x]]
        p, q = antes - antes.mean(0), despues - despues.mean(0)
        u, _, v = np.linalg.svd(p.T @ q)
        assert np.hypot(*(q - p @ (u @ v)).T).max() < 0.005 * a.a


def test_los_controles_generales_son_independientes():
    a = Animador(*con_cara())
    normal, mucho = Movimiento(), Movimiento(general=General(pelo=2.0))
    cara, punta = con_cara()[2]["cara"] > 0, (slice(235, 255), slice(103, 110))
    diferencia = 0
    for t in np.linspace(0, 1, 12, endpoint=False):
        uno, dos = movido(a, normal, t), movido(a, mucho, t)
        assert all(np.allclose(p[cara], q[cara], atol=1e-3) for p, q in zip(uno, dos))
        diferencia = max(diferencia, np.abs(uno[0] - dos[0])[punta].max())
    assert diferencia > 0.01 * a.a
    quieto = Movimiento(general=General(0, 0, 0, 0), parpadeo=True)
    assert np.array_equal(a.fotograma(0.3, quieto), a.fotograma(0.7, quieto))


def test_el_movimiento_crece_con_la_cara():
    # El doble de imagen, el doble de recorrido: no hay medidas en píxeles.
    imagen, figura, zonas = con_cara()
    chico, grande = Animador(imagen, figura, zonas, ancho=ANCHO), Animador(imagen, figura, zonas, ancho=2 * ANCHO)
    m = Movimiento()
    for t in (0.2, 0.5):
        uno = chico.desplazamiento(t, m)[1][130, 150] / chico.a
        assert grande.desplazamiento(t, m)[1][260, 300] / grande.a == pytest.approx(uno, rel=0.03)


def test_sin_cara_se_estima_y_avisa():
    assert Animador(muneco(), PERSONAJE, ZONAS).a_estimado
    a = Animador(*con_cara())
    assert not a.a_estimado and a.a == pytest.approx(70 / 1.2, rel=0.05)


def test_cada_mechon_tiene_su_retraso():
    figura = zona(60, 40, 240, 160) | zona(60, 160, 85, 400) | zona(215, 160, 240, 400)
    puntas = zona(60, 160, 85, 400) | zona(215, 160, 240, 400)
    capas = (Capa("p", "Pelo", PELO, 10, 0),)
    a = Animador(muneco(), figura, {"p": puntas}, capas=capas)
    m = Movimiento(capas=capas)
    dx = np.array([a.desplazamiento(t, m)[0][385, [72, 228]] for t in np.linspace(0, 1, 60, endpoint=False)])
    fases = np.angle(np.fft.fft(dx, axis=0)[1])
    assert 0.05 < abs(np.angle(np.exp(1j * (fases[0] - fases[1])))) < 1.2


def test_los_preajustes_van_de_menos_a_mas():
    sutil, normal, marcado = (PREAJUSTES[n] for n in ("Sutil", "Normal", "Marcado"))
    for control in ("respiracion", "cabeza", "pelo"):
        assert getattr(sutil, control) < getattr(normal, control) < getattr(marcado, control) <= 2


@pytest.mark.parametrize("mitad", [False, True])
@pytest.mark.parametrize("transparente", [False, True])
@pytest.mark.parametrize("tipo", TIPOS)
def test_redibujar_solo_lo_que_cambia_da_lo_mismo(tipo, transparente, mitad):
    ojo = Ojo(((.4, .25), (.5, .23), (.6, .25)), ((.4, .29), (.5, .30), (.6, .29)), (250, 200, 180))
    # Una zona chica y con fuerza: el caso donde la región podría quedarse corta.
    capas = (capa_de("z", tipo), replace(capa_de("c", GIRO), fuerza=4))
    m = Movimiento(duracion=1, fps=10, capas=capas, parpadeo=True, parpadeo_momento=0.3, general=General(2, 2, 2, 2))
    a = Animador(muneco(transparente), PERSONAJE, {"z": zona(150, 200, 200, 300), "c": zona(110, 60, 190, 120)},
                 (ojo,), capas=capas, ancho=ANCHO, alto=ALTO - 1)
    clip = a.animar(m, mitad=mitad).fotogramas
    entero = np.stack([a.fotograma(i / m.cantidad, m, mitad) for i in range(m.cantidad)])
    assert np.abs(clip.astype(int) - entero).max() <= 1


# --- Color y línea del párpado ---

OJO = ojo_de_marcas((.4, .30), (.6, .30), (.5, .27), (.5, .34), (230, 190, 170))
PIEL = np.full((ALTO, ANCHO, 4), (230, 190, 170, 255), np.uint8)


def cerrado(*ojos):
    """La imagen lisa con esos ojos cerrados del todo."""
    a = Animador(PIEL, np.full((ALTO, ANCHO), 255, np.uint8), {}, ojos, capas=())
    return a.fotograma(1.18 / 4, Movimiento(duracion=4, capas=(), parpadeo=True, parpadeo_momento=1.0, parpadeo_dura=0.4)).astype(int)


def test_los_tonos_cambian_el_parpado_a_lo_ancho():
    f = cerrado(replace(OJO, tonos=((.4, .25, 200, 0, 0), (.6, .25, 0, 0, 200))))
    assert f[128, 132, 0] > f[128, 132, 2] and f[128, 168, 0] < f[128, 168, 2]
    # Con una sola muestra es un color plano, como siempre.
    assert np.array_equal(cerrado(replace(OJO, tonos=((.4, .25, *OJO.piel),))), cerrado(OJO))


def test_una_linea_mas_fina_no_deja_ver_la_pestana_original():
    imagen = PIEL.copy()
    puntos = np.rint(np.array(OJO.abierto) * (ANCHO, ALTO)).astype(np.int32)
    lienzo = np.ascontiguousarray(imagen[..., :3])
    cv2.polylines(lienzo, [puntos], False, (20, 20, 20), 4)
    imagen[..., :3] = lienzo
    m = Movimiento(duracion=4, capas=(), parpadeo=True, parpadeo_momento=1.0, parpadeo_dura=0.4)
    oscuros = {}
    for trazo in (0.3, 1.0):
        a = Animador(imagen, np.full((ALTO, ANCHO), 255, np.uint8), {}, (replace(OJO, trazo=trazo),), capas=())
        f = a.fotograma(1.18 / 4, m)
        oscuros[trazo] = (f[..., 0] < 110)
    arriba = np.s_[100:round(.31 * ALTO), 135:165]  # donde estaba la pestaña, lejos de las esquinas
    assert not oscuros[0.3][arriba].any() and oscuros[0.3].sum() < 0.6 * oscuros[1.0].sum()


def test_cambiar_un_ojo_da_lo_mismo_que_preparar_todo_de_nuevo():
    m = Movimiento(parpadeo=True, parpadeo_momento=1.0, parpadeo_dura=0.4)
    a = Animador(muneco(), PERSONAJE, ZONAS, (OJO,))
    otro = replace(OJO, piel=(10, 200, 30), trazo=0.5)
    a.poner_ojos((otro, Ojo()))
    nuevo = Animador(muneco(), PERSONAJE, ZONAS, (otro,))
    t = 1.18 / m.duracion
    assert np.array_equal(a.fotograma(t, m), nuevo.fotograma(t, m))
    assert not np.array_equal(a.fotograma(t, m), Animador(muneco(), PERSONAJE, ZONAS, (OJO,)).fotograma(t, m))


# --- Ayudas para seleccionar ---

def test_los_huecos_se_encuentran_y_la_ropa_blanca_se_respeta():
    imagen = np.full((300, 300, 4), 255, np.uint8)
    imagen[50:280, 60:240, :3] = 90
    imagen[100:160, 80:120, :3] = 255  # hueco entre el brazo y el cuerpo
    imagen[190:250, 150:210, :3] = np.random.default_rng(1).integers(246, 256, (60, 60, 3), np.uint8)  # camiseta con sus tonos
    huecos = huecos_del_fondo(imagen)
    assert huecos[102:158, 82:118].all() and huecos[192:248, 152:208].mean() < 0.05
    assert not huecos[:45].any()  # lo de afuera no es un hueco
    ruido = np.random.default_rng(2).integers(0, 255, (80, 80, 4), np.uint8)
    ruido[..., 3] = 255
    assert huecos_del_fondo(ruido) is None
    assert not huecos_del_fondo(muneco(transparente=True)).any()


def test_afinar_corrige_el_borde_y_nada_mas():
    pintada = cv2.dilate(PERSONAJE, np.ones((9, 9), np.uint8))
    fina = afinar_borde(muneco(), pintada, 100)
    assert (fina != PERSONAJE).sum() < 0.3 * (pintada != PERSONAJE).sum()
    vacia = np.zeros_like(PERSONAJE)
    assert afinar_borde(muneco(), vacia, 100) is vacia
