"""Pestaña de la función 2: encuadrar, cortar y exportar."""
import html
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QLineEdit, QMessageBox, QPushButton, QSpinBox)

from ..motor.config import BYTES_POR_MB, Config
from ..motor.dividir import llenar
from ..motor.medios import Clip, alto_proporcional, cargar, escalar, medir
from ..motor.proyecto import AjustesDividir, encuadre_inicial, exportar_ajustes
from .base import PestanaBase, desplazable, fila, grupo, nota, principal
from .tema import BIEN, ERROR
from .vista_previa import VistaPrevia

FILTRO = "Imágenes, GIF y video (*.png *.jpg *.jpeg *.gif *.mp4 *.webm *.mov *.mkv *.avi)"
# Tope de píxeles por fotograma en la vista previa, para que vaya fluida.
PIXELES_VISTA = 500_000
ESCALA_MINIMA, ESCALA_MAXIMA = 1.0, 5.0  # con menos de 1 quedarían márgenes vacíos


class PestanaDividir(PestanaBase):
    def __init__(self, config: Config, carpeta_salida: Path):
        self.config = config
        self.medidas = (770, 770)
        super().__init__(self._inicial(next(iter(config.expositores))))
        self.ruta: Path | None = None  # archivo de origen, si lo hay
        self.clip: Clip | None = None  # animación recibida de otra pestaña, en tamaño de vista previa
        self.fuente = None  # prepara un generador de clips por FPS para la exportación
        self.ojos = ()
        self._final = None  # última animación final y con qué medidas se hizo
        self.titulo = ""
        self.al_recibir = None  # aviso único para quien espera la animación
        self._crear_controles(carpeta_salida)
        self._mostrar_estado()
        self._activar()

    # --- Construcción ---

    def _crear_controles(self, carpeta_salida: Path) -> None:
        self.vista = VistaPrevia()
        self.vista.movida.connect(lambda x, y: self._cambiar(x=x, y=y))
        self.vista.zoom.connect(self._hacer_zoom)
        self.vista.zona_marcada.connect(self._guardar_zona)

        self.abrir = QPushButton("Abrir archivo...")
        self.abrir.clicked.connect(self._elegir_archivo)

        self.expositor = QComboBox()
        for clave, e in self.config.expositores.items():
            medidas = f"{len(e.anchos)} x {e.anchos[0]}" if len(set(e.anchos)) == 1 else " + ".join(map(str, e.anchos))
            self.expositor.addItem(f"{e.nombre} ({medidas} px)", clave)
        self.expositor.currentIndexChanged.connect(self._cambiar_expositor)
        self.alto = self._numero(1, 4000, "alto")
        self.separacion = self._numero(0, 100, "separacion")
        self.escala = QDoubleSpinBox(minimum=ESCALA_MINIMA * 100, maximum=ESCALA_MAXIMA * 100,
                                     singleStep=1, decimals=1, suffix=" %")
        self.escala.valueChanged.connect(lambda v: self._cambiar(escala=v / 100))
        self.x = self._numero(-10000, 10000, "x")
        self.y = self._numero(-10000, 10000, "y")
        encuadre = QFormLayout()
        for texto, control in (("Expositor", self.expositor), ("Altura", self.alto),
                               ("Separación", self.separacion), ("Zoom", self.escala),
                               ("Horizontal", self.x), ("Vertical", self.y)):
            encuadre.addRow(texto, control)
        encuadre.addRow(nota("Arrastra la imagen para moverla y usa la rueda para el zoom."))

        self.fps = QComboBox()
        self.fps.addItem("Automático", None)
        for f in self.config.fps_permitidos:
            self.fps.addItem(str(f), f)
        self.fps.currentIndexChanged.connect(lambda: self._cambiar(fps=self.fps.currentData()))
        self.marcar = QPushButton("Marcar zona", checkable=True)
        self.marcar.setToolTip("Dibuja un recuadro sobre los ojos u otro detalle para proteger sus colores.")
        self.marcar.toggled.connect(self.vista.marcar)
        self.quitar = QPushButton("Quitar")
        self.quitar.clicked.connect(lambda: self._cambiar(zona=None))
        self.mp4 = QCheckBox("Guardar también un MP4 sin cortes")
        self.mp4.toggled.connect(lambda v: self._cambiar(mp4=v))
        self.tira_alta = QCheckBox("Crear copias para tira alta (3B a 21)")
        self.tira_alta.setToolTip("Truco de la comunidad para que Steam acepte tiras más altas que anchas.\n"
                                  "Las copias van en la subcarpeta tira_alta.")
        self.tira_alta.toggled.connect(lambda v: self._cambiar(tira_alta=v))
        self._base_salida = carpeta_salida
        self._sugerida = str(carpeta_salida / self.estado.expositor)
        self.carpeta = QLineEdit(self._sugerida)
        elegir = QPushButton("Cambiar...")
        elegir.clicked.connect(self._elegir_carpeta)
        salida = QFormLayout()
        salida.addRow("FPS", self.fps)
        salida.addRow("Colores", fila(self.marcar, self.quitar))
        salida.addRow(self.mp4)
        salida.addRow(self.tira_alta)
        salida.addRow("Carpeta", fila(self.carpeta, elegir))

        self.exportar = QPushButton("Exportar")
        self.exportar.clicked.connect(lambda: self._exportar(False))
        self.ajustar = principal("Ajustar al límite")
        self.ajustar.setToolTip("Exporta buscando la mejor calidad que entre en el peso permitido.")
        self.ajustar.clicked.connect(lambda: self._exportar(True))
        self.lateral = desplazable(grupo("Encuadre", encuadre), grupo("Salida", salida))
        self._armar(self.vista, [self.abrir, self.nombre], self.lateral,
                    [fila(self.deshacer, self.rehacer, self.restablecer), fila(self.exportar, self.ajustar)])

    def _numero(self, minimo: int, maximo: int, campo: str) -> QSpinBox:
        control = QSpinBox(minimum=minimo, maximum=maximo, suffix=" px")
        control.valueChanged.connect(lambda v: self._cambiar(**{campo: v}))
        return control

    # --- Estado ---

    def _inicial(self, clave: str) -> AjustesDividir:
        return encuadre_inicial(self.config, clave, self.medidas)

    def _cambiar(self, **campos) -> None:
        self._poner_estado(self._sin_margenes(replace(self.estado, **campos)))

    def _sin_margenes(self, estado: AjustesDividir) -> AjustesDividir:
        c = llenar(estado.corte(self.config), self.medidas)
        return replace(estado, alto=c.alto, escala=c.escala, x=c.x, y=c.y)

    def _mostrar_estado(self) -> None:
        e = self.estado
        # Al cambiar de expositor, conserva siempre una ruta elegida a mano.
        if self.carpeta.text() == self._sugerida:
            self._sugerida = str(self._base_salida / e.expositor)
            self.carpeta.setText(self._sugerida)
        valores = ((self.alto, e.alto), (self.separacion, e.separacion), (self.escala, e.escala * 100),
                   (self.x, e.x), (self.y, e.y))
        combos = ((self.expositor, e.expositor), (self.fps, e.fps))
        casillas = ((self.mp4, e.mp4), (self.tira_alta, e.tira_alta))
        # Sin bloquear las señales, cada control volvería a cambiar el estado.
        for control, valor in valores:
            control.blockSignals(True)
            if control is self.alto:
                control.setMaximum(max(1, llenar(replace(e, alto=4000).corte(self.config), self.medidas).alto))
            control.setValue(valor)
            control.blockSignals(False)
        for control, valor in combos:
            control.blockSignals(True)
            control.setCurrentIndex(control.findData(valor))
            control.blockSignals(False)
        for control, valor in casillas:
            control.blockSignals(True)
            control.setChecked(valor)
            control.blockSignals(False)
        self.separacion.setEnabled(len(self.config.expositores[e.expositor].anchos) > 1)
        self.quitar.setEnabled(e.zona is not None)
        self.vista.configurar(e.corte(self.config), e.fps, e.zona)
        self._botones_historial()

    def _restablecer(self) -> None:
        self._registrar()
        self.estado = self._inicial(self.estado.expositor)
        self._registrar()
        self._mostrar_estado()

    def _cambiar_expositor(self) -> None:
        # Cada expositor tiene otro ancho: conservar el encuadre anterior no tendría sentido.
        nuevo = self._inicial(self.expositor.currentData())
        self._cambiar(expositor=nuevo.expositor, alto=nuevo.alto, separacion=nuevo.separacion,
                      escala=1.0, x=0, y=0)

    def _hacer_zoom(self, factor: float, px: float, py: float) -> None:
        e = self.estado
        escala = min(ESCALA_MAXIMA, max(ESCALA_MINIMA, e.escala * factor))
        real = escala / e.escala
        self._cambiar(escala=escala, x=round(px - (px - e.x) * real), y=round(py - (py - e.y) * real))

    def _guardar_zona(self, zona) -> None:
        self.marcar.setChecked(False)
        self._cambiar(zona=zona)

    # --- Archivos y tareas ---

    def _elegir_archivo(self) -> None:
        ruta, _ = QFileDialog.getOpenFileName(self, "Abrir archivo", "", FILTRO)
        if ruta:
            self.abrir_archivo(Path(ruta))

    def _elegir_carpeta(self) -> None:
        ruta = QFileDialog.getExistingDirectory(self, "Carpeta de salida", self.carpeta.text())
        if ruta:
            self.carpeta.setText(ruta)

    def abrir_archivo(self, ruta: Path, estado: AjustesDividir | None = None, despues=None) -> None:
        """`estado` trae el encuadre de un proyecto; `despues` se llama con todo ya cargado."""
        if self.tarea:
            return

        def trabajo(progreso, cancelado):
            progreso(0.2, "Abriendo")
            ancho, alto = medir(ruta)
            reducido = max(1, min(ancho, int((PIXELES_VISTA * ancho / alto) ** 0.5)))
            return cargar(ruta, self.config.fps_permitidos, reducido, cancelado=cancelado), (ancho, alto)

        def listo(resultado):
            vista, medidas = resultado
            self._abrir(vista, medidas, ruta.stem, ruta.name, estado)
            self.ruta = ruta
            self.nombre.setToolTip(str(ruta))
            if despues:
                despues()

        self._iniciar(trabajo, listo)

    def limpiar(self) -> None:
        """Deja la pestaña como recién abierta."""
        self.medidas, self.titulo, self.ruta, self.clip = (770, 770), "", None, None
        self.fuente, self.ojos, self._final = None, (), None
        self.nombre.setText("Ningún archivo abierto")
        self.vista.poner_clip(None, self.medidas)
        self._empezar_historial(self._inicial(next(iter(self.config.expositores))))
        self.resultado.clear()
        self._activar()

    def _abrir(self, vista: Clip, medidas, titulo: str, texto: str, estado) -> None:
        self.medidas, self.titulo, self.ruta, self.clip = medidas, titulo, None, None
        self.fuente, self.ojos, self._final = None, (), None
        self.nombre.setText(f"{texto} ({medidas[0]}x{medidas[1]} px)")
        self.vista.poner_clip(vista, medidas)
        self._empezar_historial(self._sin_margenes(estado) if estado else self._inicial(self.estado.expositor))
        self.resultado.clear()

    def recibir(self, clip: Clip, titulo: str, medidas, fuente, ojos, estado: AjustesDividir | None = None) -> None:
        """Toma el resultado de otra pestaña, sin pasar por un archivo.

        `clip` es para verlo. Al exportar, `fuente` lo dibuja de nuevo en el tamaño exacto.
        """
        if self.tarea:
            return
        ancho, alto = medidas
        reducido = max(1, min(ancho, int((PIXELES_VISTA * ancho / alto) ** 0.5)))

        def trabajo(progreso, _):
            progreso(0.2, "Recibiendo la animación")
            medida = (reducido, alto_proporcional(ancho, alto, reducido))
            if medida == (clip.ancho, clip.alto):
                return clip
            return Clip(np.stack([escalar(f, *medida) for f in clip.fotogramas]), clip.fps)

        def listo(vista):
            self._abrir(vista, (ancho, alto), titulo, titulo, estado)
            self.clip, self.fuente, self.ojos = vista, fuente, ojos
            self.nombre.setToolTip("")
            self._activar()
            if self.al_recibir:
                self.al_recibir()
                self.al_recibir = None

        self._iniciar(trabajo, listo)

    def _version_final(self, ancho: int, fps: int, generar) -> Clip:
        """Dibuja la animación recibida, o repite la última si no cambió el tamaño."""
        if not self._final or self._final[0] != (ancho, fps):
            self._final = None  # suelta la anterior antes de pedir memoria para la nueva
            self._final = (ancho, fps), generar(fps)
        return self._final[1]

    def _pedir_permiso(self, aviso: str) -> None:
        pregunta = f"{aviso}\n\n¿Bajar más los FPS y los colores? Se va a notar en la calidad."
        if QMessageBox.question(self, "Ajustar al límite", pregunta) == QMessageBox.StandardButton.Yes:
            self._despues = lambda: self._exportar(True, permitir_menos=True)
        else:
            self._mostrar_fallo(f"{aviso} No se guardó nada. Acorta la animación o reduce su altura.")

    def _exportar(self, ajustar: bool, permitir_menos=False) -> None:
        estado, medidas = self.estado, self.medidas
        ruta, recibido, titulo = self.ruta, self.clip, self.titulo
        ancho, ojos = estado.corte(self.config).ancho_imagen, self.ojos
        texto = self.carpeta.text().strip()
        if not texto:
            self._mostrar_fallo("Elige una carpeta de salida.")
            return

        def trabajo(progreso, cancelado):
            progreso(0.01, "Leyendo el archivo")
            otros_fps = None
            if recibido is not None:
                generar = self.fuente(ancho, progreso, cancelado)
                clip = self._version_final(ancho, estado.fps or recibido.fps, generar)
                if ajustar:
                    otros_fps = lambda fps: self._version_final(ancho, fps, generar)
                else:
                    del generar
            else:
                clip = cargar(ruta, self.config.fps_permitidos, ancho, estado.fps, cancelado)
            return exportar_ajustes(
                clip, estado, medidas, Path(texto), titulo, self.config, ajustar=ajustar,
                originales=[ruta] if ruta else [], progreso=progreso, cancelado=cancelado,
                ojos=ojos, otros_fps=otros_fps, permitir_menos=permitir_menos)

        self._iniciar(trabajo, lambda informe: self._mostrar_informe(informe, ajustar))

    def _activar(self) -> None:
        super()._activar()
        for boton in (self.exportar, self.ajustar, self.restablecer, self.marcar):
            boton.setEnabled(self.ruta is not None or self.clip is not None)

    # --- Resultado ---

    def _mostrar_informe(self, informe, ajustado: bool) -> None:
        lineas = []
        if informe.ajustes:
            total = sum(p.peso for p in informe.piezas) / BYTES_POR_MB
            lineas.append(f"<b>{informe.ajustes.fps} FPS, {informe.ajustes.colores} colores, {total:.2f} MB en total</b>")
        for n, pieza in enumerate(informe.piezas, 1):
            color = BIEN if pieza.peso < self.config.peso_maximo else ERROR
            lineas.append(f'Pieza {n}: {pieza.ancho}x{pieza.alto} px, '
                          f'<b style="color:{color}">{pieza.peso / BYTES_POR_MB:.2f} MB</b>'
                          + (f", {pieza.peso_por_fotograma / 1024:.1f} KB por fotograma" if informe.ajustes else ""))
        lineas += [f"Ajuste - {html.escape(c)}" for c in informe.cambios]
        if informe.problemas:
            lineas.append("<b>No se guardó nada:</b>")
            lineas += [html.escape(p) for p in informe.problemas]
            if not ajustado and any(p.peso >= self.config.peso_maximo and p.formato == "GIF"
                                    for p in informe.piezas):
                lineas.append("Prueba con «Ajustar al límite».")
        else:
            carpeta = informe.rutas[0].resolve().parent.name
            lineas.append(f"<b>Guardado en la carpeta «{html.escape(carpeta)}»</b>")
            if (self.estado.mp4 or self.estado.tira_alta) and informe.piezas[0].formato == "PNG":
                lineas.append("La imagen es fija: el MP4 y la tira alta solo se crean con animaciones.")
        self.resultado.setText("<br>".join(lineas))
