"""Pestaña de la función 1: elegir al personaje, animar y enviar el resultado."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFormLayout, QLabel,
                               QPushButton, QSlider, QTabWidget)

from ..motor.config import Config
from ..motor.errores import ErrorShowcase
from ..motor.caras import Cara, cara_de_lineas
from ..motor.mascara import afinar_borde, huecos_del_fondo
from ..motor.medios import IMAGENES, escalar, leer_imagen
from ..motor.parpadeo import Ojo, ojo_de_marcas
from ..motor import proyecto
from ..motor.respirar import (PREAJUSTES, Animador, Movimiento,
                              movimiento_clasico, movimiento_natural)
from ..motor.proyecto import AjustesRespirar
from ..motor.zonas import CARA, ancho_de_cara, cara_de_zona, corregir, proponer
from .base import PestanaBase, desplazable, fila, grupo, nota, principal
from .lienzo import Lienzo

DE_OJOS = ("ojo", "piel", "tono")  # herramientas de la página «Parpadeo»
LADO_EDICION = 1200  # las máscaras se pintan sobre una copia de este tamaño como máximo
PIXELES_ENVIO = 500_000  # la que se manda a Dividir para encuadrar; al exportar se dibuja de nuevo
PIXELES_VISTA = 230_000  # tamaño de la animación en pantalla, para que vaya fluida
MARCAS_OJO = ("una esquina del ojo", "la otra esquina", "el centro de la pestaña de arriba", "el borde de abajo del ojo")
MEMORIA_VISTA = 96 * 1024 * 1024  # tope para guardar cuadros ya mostrados en el bucle


def _proponer_estado(imagen: np.ndarray, cara: Cara | None, estado: AjustesRespirar, figura=None) -> AjustesRespirar:
    """Zonas propuestas desde la cara. Los ojos cambian solo si se trazaron las líneas."""
    ojos = estado.ojos
    if cara and cara.ojos:
        # El color de piel lo elige la persona: se conserva aunque el ojo se ubique de nuevo.
        ojos = tuple(replace(viejo, abierto=nuevo.abierto, cerrado=nuevo.cerrado)
                     for nuevo, viejo in zip((*cara.ojos, Ojo()), ojos))
    movimiento = replace(estado.movimiento, parpadeo=any(o.completo for o in ojos))
    return AjustesRespirar(movimiento, proponer(imagen, cara, figura), ojos)


class PestanaRespirar(PestanaBase):
    enviar = Signal(object, str, object, object)  # clip, nombre, medidas y fuente

    def __init__(self, config: Config):
        super().__init__(AjustesRespirar())
        self.config = config
        self.ruta: Path | None = None
        self.original: np.ndarray | None = None
        self._animador: Animador | None = None
        self._propuesto = None  # último estado guardado para esta imagen
        self._figura = None  # la silueta que propuso el programa; si la del estado es otra, se corrigió a mano
        self._preparado = None  # zonas con las que se hizo el animador
        self._ojos_puestos = None  # ojos que tiene ahora
        self._crear_controles()
        self._elegir_herramienta("pincel")
        self._mostrar_estado()
        self._activar()

    # --- Construcción ---

    def _crear_controles(self) -> None:
        self.vista = Lienzo()
        self.vista.zona_pintada.connect(self._pintar)
        self.vista.punto.connect(self._marcar_punto)
        self.vista.lineas_listas.connect(self._proponer_desde_lineas)
        self.vista.ojo_movido.connect(lambda _, ojo: self._cambiar_ojo(ojo))

        self.abrir = QPushButton("Abrir imagen...")
        self.abrir.clicked.connect(self._elegir_archivo)
        self.editar = QPushButton("Editar", checkable=True, checked=True)
        self.animacion = QPushButton("Ver animación", checkable=True)
        modos = QButtonGroup(self)
        modos.addButton(self.editar)
        modos.addButton(self.animacion)
        self.animacion.toggled.connect(self._cambiar_vista)

        self.herramientas = {}
        self._grupo_herramientas = QButtonGroup(self)
        for clave, texto in (("pincel", "Pincel"), ("poligono", "Polígono"), ("ojo", "Marcar ojo"),
                             ("piel", "Color de piel"), ("tono", "Sumar tono"), ("lineas", "Marcar la cara")):
            boton = QPushButton(texto, checkable=True)
            boton.clicked.connect(lambda _, c=clave: self._pulsar_herramienta(c))
            self._grupo_herramientas.addButton(boton)
            self.herramientas[clave] = boton
        self.herramientas["poligono"].setToolTip("Un clic por punto. Doble clic o Enter para cerrarlo; Esc lo descarta.")
        self.quitar = QCheckBox("Quitar en vez de agregar")
        self.quitar.toggled.connect(lambda v: self.vista.cambiar_modo(quitar=v))
        self.vaciar = QPushButton("Vaciar selección")
        self.vaciar.clicked.connect(self._vaciar)
        self.pincel = QSlider(Qt.Orientation.Horizontal, minimum=2, maximum=200, value=40)
        self.pincel.valueChanged.connect(lambda v: self.vista.cambiar_modo(tamano=v))
        zonas, pintar = QFormLayout(), QFormLayout()
        self.herramientas["lineas"].setToolTip("Tres líneas a pulso: sobre los ojos, bajo los ojos y de la frente al mentón. "
                                               "Con ellas se ubican la cara, los ojos y lo que se mueve.")
        zonas.addRow(self.herramientas["lineas"])
        zonas.addRow(nota("Pinta lo que falte del personaje y quita lo que sobre. Todo lo demás es fondo."))
        self.de_nuevo = QPushButton("Seleccionar de nuevo")
        self.de_nuevo.setToolTip("Vuelve a separar al personaje del fondo, sin tus retoques. Se puede deshacer.")
        self.de_nuevo.clicked.connect(self._seleccionar_de_nuevo)
        zonas.addRow(self.de_nuevo)
        pintar.addRow(fila(self.herramientas["pincel"], self.herramientas["poligono"]))
        pintar.addRow("Tamaño", self.pincel)
        pintar.addRow(self.quitar)
        pintar.addRow(self.vaciar)
        self.huecos = QPushButton("Quitar huecos")
        self.huecos.setToolTip("Sobre un fondo blanco o de un solo color, deja fuera los huecos entre un brazo y el cuerpo. "
                               "Si también quita ropa del mismo color, deshazlo y usa el pincel.")
        self.huecos.clicked.connect(self._quitar_huecos)
        self.afinar = QPushButton("Ajustar borde")
        self.afinar.setToolTip("Acerca el borde de la selección al del dibujo. Lo de adentro y lo de afuera no cambia.")
        self.afinar.clicked.connect(self._afinar)
        pintar.addRow(fila(self.huecos, self.afinar))
        pintar.addRow(nota("Rueda para acercar, botón derecho para mover la vista."))

        self.preajuste = QComboBox()
        self.preajuste.addItems([*PREAJUSTES, "Natural", "Personalizado"])
        self.preajuste.activated.connect(self._elegir_preajuste)
        self.guardar_preajuste = QPushButton("Guardar...")
        self.guardar_preajuste.setToolTip("Guarda cómo se mueve todo, sin la selección. Sirve con cualquier imagen.")
        self.guardar_preajuste.clicked.connect(self._guardar_preajuste)
        self.abrir_preajuste = QPushButton("Abrir...")
        self.abrir_preajuste.clicked.connect(self._abrir_preajuste)
        self.controles_general = {}
        general = QFormLayout()
        general.addRow("Preajuste", self.preajuste)
        self.ayuda_natural = nota("Natural · 2,7 s a 20 FPS. El parpadeo requiere ojos marcados.")
        general.addRow(self.ayuda_natural)
        general.addRow(fila(self.guardar_preajuste, self.abrir_preajuste))
        for campo, texto in (("respiracion", "Respiración"), ("cabeza", "Cabeza"), ("pelo", "Pelo"),
                             ("parpadeo", "Parpadeo")):
            general.addRow(texto, self._deslizador(campo, 0, 2, 0.05, "%", self.controles_general, self._mover_general))
        general.addRow(nota("100 % es lo normal. Cada control mueve solo lo suyo. El parpadeo cambia cuánto dura."))

        self.controles = {}
        movimiento = QFormLayout()
        movimiento.addRow("Duración", self._deslizador("duracion", 1, 10, 0.2, " s"))
        self.fps = QComboBox()
        for f in self.config.fps_permitidos:
            self.fps.addItem(str(f), f)
        self.fps.currentIndexChanged.connect(lambda: self._mover(fps=self.fps.currentData()))
        movimiento.addRow("FPS", self.fps)
        self.ciclos = nota()
        movimiento.addRow(self.ciclos)

        self.parpadeo = QCheckBox("Activar parpadeo")
        self.parpadeo.toggled.connect(lambda v: self._mover(parpadeo=v))
        self.ojo = QComboBox()
        self.ojo.addItems(["Ojo 1", "Ojo 2"])
        self.ojo.currentIndexChanged.connect(self._elegir_ojo)
        self.borrar_ojo = QPushButton("Borrar ojo")
        self.borrar_ojo.clicked.connect(self._borrar_ojo)
        self.estado_ojo = nota()
        parpadeo = QFormLayout()
        parpadeo.addRow(self.parpadeo)
        parpadeo.addRow(fila(self.ojo, self.borrar_ojo))
        self.herramientas["ojo"].setToolTip("Cuatro clics marcan el ojo. Después puedes arrastrar cada punto.")
        self.herramientas["piel"].setToolTip("Haz clic en la imagen sobre la piel que quieres copiar en el párpado de este ojo. "
                                             "Si al otro ojo le falta el color, usa el mismo. Reemplaza los tonos que haya.")
        self.herramientas["tono"].setToolTip("Para una piel con sombra o luz de un lado: cada clic suma el color de ese lugar, "
                                             "y el párpado pasa de uno a otro.")
        parpadeo.addRow(self.herramientas["ojo"])
        parpadeo.addRow(fila(self.herramientas["piel"], self.herramientas["tono"]))
        parpadeo.addRow(self.estado_ojo)
        self.controles_ojo = {}
        parpadeo.addRow("Línea", self._deslizador("trazo", 0.3, 2, 0.05, "%", self.controles_ojo, self._mover_ojo))
        parpadeo.addRow("Momento", self._deslizador("parpadeo_momento", 0, 10, 0.05, " s"))
        parpadeo.addRow("Cuánto dura", self._deslizador("parpadeo_dura", 0.1, 1, 0.02, " s"))

        self.boton_enviar = principal("Enviar a Dividir y exportar")
        self.boton_enviar.clicked.connect(self.enviar_a_dividir)
        self.lateral = desplazable(grupo("Corregir la selección", pintar))
        self.paginas = QTabWidget(documentMode=True)
        self.paginas.tabBar().setDrawBase(False)
        self.paginas.addTab(self.lateral, "Pintar")
        self.paginas.addTab(desplazable(grupo("Intensidad", general), grupo("Bucle", movimiento)), "General")
        self.paginas.addTab(desplazable(grupo("Parpadeo", parpadeo)), "Parpadeo")
        self.paginas.currentChanged.connect(self._cambiar_pagina)
        self._armar(self.vista, [self.abrir, self.nombre, fila(self.editar, self.animacion),
                                 grupo("Personaje", zonas)], self.paginas,
                    [fila(self.deshacer, self.rehacer, self.restablecer), self.boton_enviar])

    def _cambiar_pagina(self) -> None:
        # En Parpadeo se marcan ojos; al salir, un clic no debe seguir marcándolos.
        en_ojos = self.paginas.tabText(self.paginas.currentIndex()) == "Parpadeo"
        if en_ojos != (self.herramienta in DE_OJOS):
            viendo = self.animacion.isChecked()
            self._elegir_herramienta("ojo" if en_ojos else "pincel")
            self.animacion.setChecked(viendo)

    def _deslizador(self, campo, minimo, maximo, paso, unidad, grupo_controles=None, mover=None):
        barra = QSlider(Qt.Orientation.Horizontal, minimum=round(minimo / paso), maximum=round(maximo / paso))
        texto = QLabel()
        texto.setMinimumWidth(52)
        destino = self.controles if grupo_controles is None else grupo_controles
        barra.valueChanged.connect(lambda v: (mover or self._mover)(**{campo: round(v * destino[campo][2], 4)}))
        destino[campo] = (barra, texto, paso, unidad)
        return fila(barra, texto)

    # --- Estado ---

    def _mover(self, **campos) -> None:
        nuevo = replace(self.estado.movimiento, **campos)
        if nuevo != self.estado.movimiento:
            self._poner_estado(replace(self.estado, movimiento=nuevo))

    def _mover_general(self, **campos) -> None:
        self._mover(general=replace(self.estado.movimiento.general, **campos))

    def _elegir_preajuste(self) -> None:
        nombre = self.preajuste.currentText()
        m = self.estado.movimiento
        if nombre == "Natural":
            nuevo = movimiento_natural(m)
        elif general := PREAJUSTES.get(nombre):
            nuevo = movimiento_clasico(m, general)
        else:
            return
        if nuevo != m:
            self._registrar()
            self._poner_estado(replace(self.estado, movimiento=nuevo))
            self._registrar()

    def _guardar_preajuste(self) -> None:
        proyecto.CARPETA_PREAJUSTES.mkdir(exist_ok=True)
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar preajuste", str(proyecto.CARPETA_PREAJUSTES / "mi preajuste.json"),
                                              "Preajuste (*.json)")
        if ruta:
            self._probar(lambda: proyecto.guardar_preajuste(self.estado.movimiento, ruta))

    def _abrir_preajuste(self) -> None:
        ruta, _ = QFileDialog.getOpenFileName(self, "Abrir preajuste", str(proyecto.CARPETA_PREAJUSTES), "Preajuste (*.json)")
        if ruta:
            self._probar(lambda: self._poner_estado(replace(
                self.estado, movimiento=proyecto.aplicar_preajuste(ruta, self.estado.movimiento, self.config))))

    def _probar(self, accion) -> None:
        try:
            accion()
        except ErrorShowcase as error:
            self._mostrar_fallo(str(error))

    def _mostrar_estado(self) -> None:
        m = self.estado.movimiento
        self.de_nuevo.setEnabled(self.original is not None)
        # Un bucle de 2,7 s necesita pasos de décima. No redondear un proyecto
        # ya abierto ni cambiar la escala durante el arrastre del deslizador.
        barra, texto, paso, unidad = self.controles["duracion"]
        if paso == 0.2 and round(m.duracion * 10) % 2:
            barra.blockSignals(True)
            barra.setRange(10, 100)
            barra.blockSignals(False)
            self.controles["duracion"] = (barra, texto, 0.1, unidad)
        controles = [(m, c, v) for c, v in self.controles.items()]
        controles += [(m.general, c, v) for c, v in self.controles_general.items()]
        controles += [(self.estado.ojos[self.ojo.currentIndex()], c, v) for c, v in self.controles_ojo.items()]
        if m.natural:
            nombre = "Natural" if m == movimiento_natural(m) else "Personalizado"
        else:
            nombre = next((n for n, g in PREAJUSTES.items() if g == m.general), "Personalizado")
        self.preajuste.setCurrentText(nombre)
        self.ayuda_natural.setVisible(nombre == "Natural")
        for origen, campo, (barra, texto, paso, unidad) in controles:
            valor = getattr(origen, campo)
            barra.blockSignals(True)
            if campo == "parpadeo_momento":
                barra.setMaximum(round(m.duracion / paso))
            barra.setValue(round(valor / paso))
            barra.blockSignals(False)
            texto.setText(f"{valor:.0%}" if unidad == "%" else f"{valor:g}{unidad}")
        self.fps.blockSignals(True)
        self.fps.setCurrentIndex(self.fps.findData(m.fps))
        self.fps.blockSignals(False)
        self.parpadeo.blockSignals(True)
        self.parpadeo.setChecked(m.parpadeo)
        self.parpadeo.blockSignals(False)
        veces = "1 respiración" if m.ciclos == 1 else f"{m.ciclos} respiraciones"
        self.ciclos.setText(f"{veces} por bucle, {m.cantidad} fotogramas.")

        n = self.ojo.currentIndex()
        ojo = self.estado.ojos[n]
        self.estado_ojo.setText(self._guia_ojo())
        color = "#%02x%02x%02x" % ojo.piel if ojo.piel else ""
        self.herramientas["piel"].setStyleSheet(f"QPushButton {{ border-bottom: 4px solid {color}; }}" if color else "")
        self.vista.ojos, self.vista.ojo_activo = self.estado.ojos, n
        self.vista.poner_zonas(self.estado.zonas)
        if self.animacion.isChecked():
            self._animar()
        self._botones_historial()

    def _restablecer(self) -> None:
        """Vuelve a los valores iniciales de movimiento. La selección y los ojos se conservan."""
        self._registrar()
        parpadeo = any(o.completo for o in self.estado.ojos)
        self._poner_estado(replace(self.estado, movimiento=Movimiento(parpadeo=parpadeo)))
        self._registrar()

    # --- Editar ---

    def _pulsar_herramienta(self, clave: str) -> None:
        # Con las tres líneas ya a la vista, pulsar de nuevo las borra para trazarlas otra vez.
        if clave == "lineas" == self.herramienta and self.editar.isChecked() and len(self.vista.lineas) == 3:
            self.vista.lineas = []
        self._elegir_herramienta(clave)

    def _elegir_herramienta(self, clave: str) -> None:
        self.herramienta = clave
        self.herramientas[clave].setChecked(True)
        self.vista.cambiar_modo(herramienta={"pincel": "pincel", "poligono": "poligono", "ojo": "ojos",
                                             "lineas": "lineas"}.get(clave, "puntos"),
                                ver_zonas=clave not in (*DE_OJOS, "lineas"),
                                ver_tonos=clave in DE_OJOS, marcas=[])
        self.editar.setChecked(True)
        self.estado_ojo.setText(self._guia_ojo())

    def _pintar(self, _, mascara: np.ndarray) -> None:
        self._registrar()  # cada trazo se deshace por separado
        # Las zonas del movimiento siguen a la figura: lo agregado se mueve y lo quitado queda quieto.
        zonas = corregir(self.vista.imagen, self.estado.zonas, mascara)
        self._poner_estado(replace(self.estado, zonas=zonas))
        self._registrar()

    def _vaciar(self) -> None:
        if self.original is not None:
            self._pintar("personaje", np.zeros_like(self.estado.zonas["personaje"]))

    def _quitar_huecos(self) -> None:
        figura = self.estado.zonas["personaje"]
        huecos = huecos_del_fondo(self.vista.imagen)
        if huecos is None:
            self.resultado.setText("El fondo no es de un solo color. Quita los huecos con el pincel o el polígono.")
        elif not (huecos & (figura > 0)).any():
            self.resultado.setText("No se encontraron huecos del color del fondo dentro del personaje.")
        else:
            self.editar.setChecked(True)
            # Solo se quitan los huecos: lo demás puede tener retoques.
            self._pintar("personaje", np.where(huecos, 0, figura).astype(np.uint8))

    def _afinar(self) -> None:
        figura = self.estado.zonas["personaje"]
        if self.tarea or not figura.any():
            self.resultado.setText("Primero pinta al personaje, aunque sea a grandes rasgos.")
            return
        self.editar.setChecked(True)
        imagen, (a, _) = self.vista.imagen, ancho_de_cara(self.estado.zonas.get(CARA), figura)

        def trabajo(progreso, cancelado):
            progreso(0.3, "Ajustando el borde")
            return afinar_borde(imagen, figura, a)

        def listo(fina):
            if np.array_equal(fina, figura):
                self.resultado.setText("El borde quedó igual: no se distingue mejor por el color.")
            else:
                self._pintar("personaje", fina)

        self._iniciar(trabajo, listo)

    def _guia_ojo(self) -> str:
        """El paso que sigue para el ojo elegido."""
        n = self.ojo.currentIndex()
        ojo, otro = self.estado.ojos[n], self.estado.ojos[1 - n]
        if not ojo.marcado:
            if self.herramienta != "ojo":
                return "Este ojo no está marcado y no va a parpadear. Pulsa «Marcar ojo»."
            hechas = len(self.vista.marcas)
            return f"Clic {hechas + 1} de 4: {MARCAS_OJO[hechas]}. Acerca con la rueda del mouse."
        if not ojo.piel:
            return "Falta el color: pulsa «Color de piel» y haz clic en la piel, cerca del ojo."
        if self.herramienta == "tono" and len(ojo.tonos) < 2:
            return "Haz clic en la piel cerca del ojo, donde cambie el color. Con dos o más tonos, el párpado pasa de uno a otro."
        guia = "Listo. Arrastra los puntos para corregir. Blanco: pestaña de arriba. Amarillo: donde cierra."
        if not otro.completo:
            guia += f" Falta el ojo {2 - n}: por ahora solo parpadea este."
        return guia

    def _elegir_ojo(self) -> None:
        self.vista.marcas = []
        self._mostrar_estado()

    def _borrar_ojo(self) -> None:
        """Lo deja vacío y listo para marcarlo de nuevo. El color elegido se conserva."""
        piel = self.estado.ojos[self.ojo.currentIndex()].piel
        self._elegir_herramienta("ojo")
        self._cambiar_ojo(Ojo(piel=piel))

    def _mover_ojo(self, **campos) -> None:
        """Un control del ojo elegido. Los cambios seguidos se deshacen de una vez."""
        n, ojos = self.ojo.currentIndex(), list(self.estado.ojos)
        nuevo = replace(ojos[n], **campos)
        if nuevo != ojos[n]:
            ojos[n] = nuevo
            self._poner_estado(replace(self.estado, ojos=tuple(ojos)))

    def _cambiar_ojo(self, ojo: Ojo) -> None:
        n, ojos = self.ojo.currentIndex(), list(self.estado.ojos)
        # Al completar el primer ojo se activa el parpadeo, sin tener que buscar la casilla.
        primero = ojo.completo and not any(o.completo for o in ojos)
        ojos[n] = ojo
        # Un color elegido sirve para el otro ojo mientras no tenga el suyo.
        if ojo.piel and not ojos[1 - n].piel:
            ojos[1 - n] = replace(ojos[1 - n], piel=ojo.piel)
        self._registrar()
        movimiento = replace(self.estado.movimiento, parpadeo=self.estado.movimiento.parpadeo or primero)
        self._poner_estado(replace(self.estado, ojos=tuple(ojos), movimiento=movimiento))
        self._registrar()

    def _marcar_punto(self, x: float, y: float) -> None:
        ojo = self.estado.ojos[self.ojo.currentIndex()]
        if self.herramienta in ("piel", "tono"):
            alto, ancho = self.vista.imagen.shape[:2]
            px, py = int(x * ancho), int(y * alto)
            # Promedia un cuadro chico para no tomar justo un píxel raro.
            cerca = self.vista.imagen[max(0, py - 1):py + 2, max(0, px - 1):px + 2, :3]
            color = tuple(int(c) for c in cerca.reshape(-1, 3).mean(0).round())
            tono = (x, y, *color)
            if self.herramienta == "piel":
                # Queda también como primer tono, para que el siguiente se mezcle con este.
                self._cambiar_ojo(replace(ojo, piel=color, tonos=(tono,)))
            else:
                self._cambiar_ojo(replace(ojo, piel=ojo.piel or color, tonos=(*ojo.tonos, tono)))
            return
        # Con el ojo ya marcado, un clic suelto no lo deforma: solo se arrastran sus puntos.
        if ojo.marcado:
            return
        self.vista.marcas = [*self.vista.marcas, (x, y)]
        if len(self.vista.marcas) == len(MARCAS_OJO):
            marcas, self.vista.marcas = self.vista.marcas, []
            nuevo = ojo_de_marcas(*marcas)
            self._cambiar_ojo(replace(ojo, abierto=nuevo.abierto, cerrado=nuevo.cerrado))
        else:
            self.vista.update()
            self.estado_ojo.setText(self._guia_ojo())

    # --- Archivos, animación y envío ---

    def _elegir_archivo(self) -> None:
        ruta, _ = QFileDialog.getOpenFileName(self, "Abrir imagen", "", "Imágenes (*.png *.jpg *.jpeg)")
        if ruta:
            self.abrir_archivo(Path(ruta))

    def abrir_archivo(self, ruta: Path, estado: AjustesRespirar | None = None, despues=None) -> None:
        """`estado` trae los ajustes de un proyecto; `despues` se llama con todo ya cargado."""
        if self.tarea:
            return

        def trabajo(progreso, cancelado):
            if ruta.suffix.lower() not in IMAGENES:
                raise ErrorShowcase("Aquí se abren imágenes PNG o JPG. Los GIF y videos van en Dividir.")
            progreso(0.1, "Abriendo la imagen")
            original = leer_imagen(ruta)
            k = min(1.0, LADO_EDICION / max(original.shape[:2]))
            edicion = escalar(original, max(1, round(original.shape[1] * k)), max(1, round(original.shape[0] * k)))
            progreso(0.4, "Separando el fondo")
            if estado is None:
                guardado = proyecto.leer_zonas(ruta)
                if guardado is None or guardado.zonas["personaje"].shape != edicion.shape[:2]:
                    return original, edicion, _proponer_estado(edicion, None, AjustesRespirar()), False
                return original, edicion, guardado, True
            # Si la imagen cambió de tamaño, las zonas se adaptan. Si cambió de forma, no calzarían.
            alto, ancho = edicion.shape[:2]
            h, w = estado.zonas["personaje"].shape
            if abs(w / h - ancho / alto) > 0.02 * ancho / alto:
                raise ErrorShowcase(f"{ruta.name} no tiene la misma forma que la imagen del proyecto.")
            zonas = {n: cv2.resize(m, (ancho, alto), interpolation=cv2.INTER_NEAREST)
                     for n, m in estado.zonas.items()}
            return original, edicion, replace(estado, zonas=zonas), False

        self._recordar_zonas()

        def listo(resultado):
            self.original, edicion, inicial, recuperado = resultado
            self.ruta, self._preparado = ruta, None
            self.nombre.setToolTip(str(ruta))
            self.nombre.setText(f"{ruta.name} ({self.original.shape[1]}x{self.original.shape[0]} px)")
            self.editar.setChecked(True)
            self.vista.poner_imagen(edicion)
            self._figura = inicial.zonas["personaje"] if estado is None and not recuperado else None
            self._empezar_historial(inicial)
            self._propuesto = inicial.zonas, inicial.ojos
            self._avisar_al_abrir(recuperado)
            # De la cara sale qué se mueve y cómo: es lo primero que se pide.
            sin_cara = CARA not in inicial.zonas and estado is None
            self._elegir_herramienta("lineas" if sin_cara else "pincel")
            # Se llama recién al terminar la tarea, porque puede iniciar otra.
            self._despues = despues

        self._iniciar(trabajo, listo)

    def _avisar_al_abrir(self, recuperado: bool) -> None:
        avisos = []
        if recuperado:
            avisos.append("Se recuperó la selección que guardaste antes en esta imagen. Para que el programa la "
                          "haga otra vez, pulsa «Seleccionar de nuevo».")
        _, estimado = ancho_de_cara(self.estado.zonas.get(CARA), self.estado.zonas["personaje"])
        if estimado:
            avisos.append("Traza tres líneas sobre la cara: encima de los ojos, debajo de los ojos y de la frente al "
                          "mentón. Si tu personaje no tiene cara, déjalo así: se mueve la figura entera.")
        elif any(o.abierto and not o.piel for o in self.estado.ojos):
            avisos.append("Para el parpadeo, abre «Parpadeo», pulsa «Color de piel» y haz clic en la piel que "
                          "quieres copiar.")
        elif not any(o.completo for o in self.estado.ojos):
            avisos.append("Faltan los ojos, así que no habrá parpadeo. Pulsa «Marcar la cara», o márcalos en «Parpadeo».")
        self.resultado.setText(" ".join(avisos))

    # --- Volver a proponer ---

    def _seleccionar_de_nuevo(self) -> None:
        """Repite la selección sin los retoques, con las líneas o la cara que haya."""
        if self.tarea or self.original is None:
            return
        zona = self.estado.zonas.get(CARA)
        cara = cara_de_zona(zona) if zona is not None and zona.any() else None
        if len(self.vista.lineas) == 3:
            cara = cara_de_lineas(self.vista.imagen, self.vista.lineas)
        self._proponer_con(cara)

    def _proponer_desde_lineas(self) -> None:
        if self.tarea:
            return
        try:
            cara = cara_de_lineas(self.vista.imagen, self.vista.lineas)
        except ErrorShowcase as error:
            self.vista.lineas = []
            self.vista.update()
            self.resultado.setText(str(error))
            return
        # Si la selección se corrigió a mano, se respeta: solo se reparte de nuevo lo que se mueve.
        actual = self.estado.zonas["personaje"]
        self._proponer_con(cara, None if actual is self._figura else actual)

    def _proponer_con(self, cara: Cara | None, figura: np.ndarray | None = None) -> None:
        """Propone las zonas desde la cara. Se puede deshacer."""
        imagen, estado = self.vista.imagen, self.estado

        def trabajo(progreso, cancelado):
            progreso(0.3, "Separando al personaje")
            return _proponer_estado(imagen, cara, estado, figura)

        def listo(nuevo):
            if figura is None:
                self._figura = nuevo.zonas["personaje"]
            self._registrar()
            self._poner_estado(nuevo)
            self._registrar()
            self._avisar_al_abrir(False)

        self._iniciar(trabajo, listo)

    def _recordar_zonas(self) -> None:
        """Guarda las zonas de esta imagen si se corrigieron. Van aparte del preajuste."""
        if self.ruta and self._propuesto and self.ruta.is_file() and (
                self.estado.zonas is not self._propuesto[0] or self.estado.ojos != self._propuesto[1]):
            self._probar(lambda: proyecto.guardar_zonas(self.estado, self.ruta))
            self._propuesto = self.estado.zonas, self.estado.ojos

    def cerrar(self) -> None:
        self._recordar_zonas()
        super().cerrar()

    def limpiar(self) -> None:
        """Deja la pestaña como recién abierta."""
        self._recordar_zonas()
        self.vista.lineas = []
        self.editar.setChecked(True)
        self.ruta = self.original = self._animador = self._preparado = None
        self._propuesto = self._figura = None
        self.vista.imagen = None
        self.nombre.setText("Ningún archivo abierto")
        self._empezar_historial(AjustesRespirar())
        self.resultado.clear()
        self._activar()

    def _cambiar_vista(self, animada: bool) -> None:
        if animada:
            self._animar()
        else:
            self.vista.animar(None)

    def _marcas(self):
        """Lo que obliga a preparar de nuevo la animación. La fuerza, el retraso y los ojos no."""
        return id(self.estado.zonas)

    def _animar(self) -> None:
        """Muestra la animación. Solo la prepara de nuevo si cambiaron las zonas."""
        if self.original is None or self.tarea:
            return
        estado, marcas = self.estado, self._marcas()
        if marcas != self._preparado:
            alto, ancho = self.original.shape[:2]
            vista = max(1, min(ancho, int((PIXELES_VISTA * ancho / alto) ** 0.5)))

            def listo(animador):
                self._animador, self._preparado, self._ojos_puestos = animador, marcas, estado.ojos
                self._preparado_con = estado  # lo mantiene vivo, para que sus id sigan siendo únicos
                if self.animacion.isChecked():
                    self._reproducir()

            self._iniciar(lambda progreso, _: estado.animador(self.original, vista), listo)
        else:
            if self.estado.ojos != self._ojos_puestos:
                self._animador.poner_ojos(self.estado.ojos)
                self._ojos_puestos = self.estado.ojos
            self._reproducir()

    def _aviso(self) -> str:
        """Explica por qué la animación se ve quieta, si es el caso."""
        figura = self.estado.zonas["personaje"] > 0
        if any((self.estado.zonas[n][figura] > 0).any() for n in self.estado.zonas if n not in ("personaje", CARA)):
            return ""
        if self.estado.movimiento.parpadeo and any(o.completo for o in self.estado.ojos):
            return ""
        return ("No hay un personaje seleccionado, por eso la imagen está quieta.\n"
                "Pulsa «Editar» y píntalo con el pincel.")

    def _reproducir(self) -> None:
        self.vista.aviso = self._aviso()
        anterior = None
        cuadros = {}
        limite = MEMORIA_VISTA // (4 * self._animador.ancho * self._animador.alto)

        def generar(segundos):
            # Se guardan solo los cuadros que se han visto. Una edición invalida
            # el bucle y al salir de la animación se libera la memoria.
            nonlocal anterior
            m = self.estado.movimiento
            if m is not anterior:
                cuadros.clear()
                anterior = m
            i = int(segundos * m.fps) % m.cantidad
            if i in cuadros:
                return cuadros[i]
            cuadro = self._animador.fotograma(i / m.cantidad, m)
            if len(cuadros) < limite:
                cuadros[i] = cuadro
            return cuadro

        self.vista.animar(generar, self.estado.movimiento.fps)

    def _mostrar_fallo(self, texto: str) -> None:
        super()._mostrar_fallo(texto)
        self.editar.setChecked(True)

    def enviar_a_dividir(self) -> None:
        self._recordar_zonas()
        estado, original = self.estado, self.original
        alto, ancho = original.shape[:2]
        vista = max(1, min(ancho, int((PIXELES_ENVIO * ancho / alto) ** 0.5)))

        def trabajo(progreso, cancelado):
            progreso(0.01, "Preparando")
            return estado.animador(original, vista).animar(estado.movimiento, progreso, cancelado)

        def fuente(ancho_final, progreso, cancelado):
            # Con la misma imagen abierta se usa lo último editado, sin tener que enviarla de nuevo.
            actual = self.estado if self.original is original else estado
            return actual.versiones(original, ancho_final, progreso, cancelado)

        self._iniciar(trabajo, lambda clip: self.enviar.emit(
            clip, f"{self.ruta.stem}_respira", (ancho, alto), fuente))

    def _activar(self) -> None:
        super()._activar()
        for control in (self.boton_enviar, self.animacion, self.vaciar, self.huecos, self.afinar):
            control.setEnabled(self.original is not None)
