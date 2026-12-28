"""Ventana principal."""
import sys
from pathlib import Path

from PySide6.QtWidgets import (QApplication, QFileDialog, QMainWindow, QMessageBox, QTabWidget,
                               QWidget)

from ..motor.config import Config
from ..motor.errores import ErrorShowcase
from ..motor.proyecto import Proyecto, abrir_proyecto, guardar_proyecto
from .pestana_dividir import PestanaDividir
from .pestana_respirar import PestanaRespirar
from .tema import aplicar_tema

RAIZ = Path(__file__).resolve().parents[2]


class Ventana(QMainWindow):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.resize(1320, 860)
        self.setAcceptDrops(True)
        self.proyecto: Path | None = None
        self._guardado = None  # estado de la última vez que se guardó o abrió
        self._encuadre = None  # encuadre del proyecto, a la espera de la animación
        self.dividir = PestanaDividir(config, RAIZ / "salida" / "exportaciones")
        self.respirar = PestanaRespirar(config)
        self.respirar.enviar.connect(self._recibir_en_dividir)
        self.pestanas = QTabWidget(documentMode=True)
        self.pestanas.tabBar().setDrawBase(False)
        self.pestanas.addTab(self.respirar, "Respiración")
        self.pestanas.addTab(self.dividir, "Dividir")
        self.setCentralWidget(self.pestanas)
        menu = self.menuBar().addMenu("Proyecto")
        menu.addAction("Abrir...", "Ctrl+O", self._elegir_proyecto)
        menu.addAction("Guardar", "Ctrl+S", self.guardar)
        menu.addAction("Guardar como...", "Ctrl+Shift+S", self.guardar_como)
        self._titular()

    def _titular(self) -> None:
        nombre = f"{self.proyecto.stem} - " if self.proyecto else ""
        self.setWindowTitle(f"{nombre}Showcase GIFs Maker")

    def _recibir_en_dividir(self, clip, nombre, medidas, fuente, ojos) -> None:
        encuadre, self._encuadre = self._encuadre, None
        self.pestanas.setCurrentWidget(self.dividir)
        self.dividir.recibir(clip, nombre, medidas, fuente, ojos, encuadre)

    # --- Proyecto ---

    def _firma(self):
        r, d = self.respirar, self.dividir
        return r.ruta, r.estado, d.ruta, d.estado

    def hay_cambios(self) -> bool:
        if self._guardado is not None:
            return self._firma() != self._guardado
        return any(p.deshacer.isEnabled() for p in (self.respirar, self.dividir))

    def _ocupada(self) -> bool:
        if self.respirar.tarea or self.dividir.tarea:
            QMessageBox.information(self, "Proyecto", "Espera a que termine la tarea en curso o cancélala.")
            return True
        return False

    def guardar(self) -> bool:
        return self._guardar_en(self.proyecto) if self.proyecto else self.guardar_como()

    def guardar_como(self) -> bool:
        origen = self.respirar.ruta or self.dividir.ruta
        if origen is None:
            QMessageBox.information(self, "Proyecto", "Abre una imagen antes de guardar.")
            return False
        sugerido = self.proyecto or RAIZ / "proyectos" / f"{origen.stem}.json"
        sugerido.parent.mkdir(exist_ok=True)
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar proyecto", str(sugerido), "Proyecto (*.json)")
        return bool(ruta) and self._guardar_en(Path(ruta))

    def _guardar_en(self, ruta: Path) -> bool:
        if self._ocupada():
            return False
        r, d = self.respirar, self.dividir
        proyecto = Proyecto()
        if r.ruta:
            proyecto.imagen, proyecto.respirar = r.ruta, r.estado
        if d.ruta or (d.clip and r.ruta):
            proyecto.archivo, proyecto.dividir = d.ruta, d.estado
        try:
            guardar_proyecto(proyecto, ruta)
        except ErrorShowcase as error:
            QMessageBox.warning(self, "Proyecto", str(error))
            return False
        self.proyecto, self._guardado = ruta, self._firma()
        self._titular()
        self.statusBar().showMessage(f"Proyecto guardado en {ruta}", 6000)
        return True

    def _elegir_proyecto(self) -> None:
        inicio = self.proyecto.parent if self.proyecto else RAIZ / "proyectos"
        ruta, _ = QFileDialog.getOpenFileName(self, "Abrir proyecto", str(inicio), "Proyecto (*.json)")
        if ruta:
            self.abrir_proyecto(Path(ruta))

    def abrir_proyecto(self, ruta: Path) -> None:
        if self._ocupada() or not self._puede_descartar():
            return
        try:
            p = abrir_proyecto(ruta, self.config)
        except ErrorShowcase as error:
            QMessageBox.warning(self, "Proyecto", str(error))
            return
        for campo in ("imagen", "archivo"):
            original = getattr(p, campo)
            if original and not original.is_file():
                nueva = self._ubicar(original)
                if nueva is None:
                    return
                setattr(p, campo, nueva)
        self.respirar.limpiar()
        self.dividir.limpiar()
        self.proyecto = ruta
        self._titular()
        # Al terminar de cargar, lo abierto cuenta como guardado.
        listo = lambda: setattr(self, "_guardado", self._firma())
        self._guardado = self._encuadre = None

        def seguir():
            if p.archivo:
                self.dividir.abrir_archivo(p.archivo, p.dividir, listo)
            elif p.dividir:
                self._encuadre = p.dividir
                self.dividir.al_recibir = listo
                self.respirar.enviar_a_dividir()
            else:
                listo()

        if p.respirar:
            self.pestanas.setCurrentWidget(self.respirar)
            self.respirar.abrir_archivo(p.imagen, p.respirar, seguir)
        else:
            self.pestanas.setCurrentWidget(self.dividir)
            seguir()

    def _ubicar(self, original: Path) -> Path | None:
        QMessageBox.information(self, "Proyecto", f"No se encontró {original}.\nIndica dónde está ahora.")
        ruta, _ = QFileDialog.getOpenFileName(self, f"Ubicar {original.name}", "", f"*{original.suffix}")
        return Path(ruta) if ruta else None

    def _puede_descartar(self) -> bool:
        """Ofrece guardar antes de perder cambios. Devuelve False si se cancela."""
        if not self.hay_cambios():
            return True
        caja = QMessageBox(QMessageBox.Icon.Question, "Proyecto",
                           "Hay cambios sin guardar. ¿Quieres guardarlos?", parent=self)
        guardar = caja.addButton("Guardar", QMessageBox.ButtonRole.AcceptRole)
        descartar = caja.addButton("No guardar", QMessageBox.ButtonRole.DestructiveRole)
        caja.setEscapeButton(caja.addButton("Cancelar", QMessageBox.ButtonRole.RejectRole))
        caja.setDefaultButton(guardar)
        caja.exec()
        if caja.clickedButton() is guardar:
            return self.guardar()
        return caja.clickedButton() is descartar

    # --- Ventana ---

    def dragEnterEvent(self, evento):
        if any(u.isLocalFile() for u in evento.mimeData().urls()):
            evento.acceptProposedAction()

    def dropEvent(self, evento):
        ruta = Path(next(u.toLocalFile() for u in evento.mimeData().urls() if u.isLocalFile()))
        if ruta.suffix.lower() == ".json":
            self.abrir_proyecto(ruta)
        else:
            self.pestanas.currentWidget().abrir_archivo(ruta)

    def closeEvent(self, evento):
        # Una exportación en curso se cancela solo si de verdad se va a cerrar.
        if self.hay_cambios() and self._ocupada() or not self._puede_descartar():
            evento.ignore()
            return
        self.respirar.cerrar()
        self.dividir.cerrar()
        super().closeEvent(evento)


def abrir(config: Config) -> int:
    # Que exista desde el principio, para encontrarla antes de la primera exportación.
    (RAIZ / "salida" / "exportaciones").mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv[:1])
    aplicar_tema(app)
    ventana = Ventana(config)
    ventana.show()
    return app.exec()
