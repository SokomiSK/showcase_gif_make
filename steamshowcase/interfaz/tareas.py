"""Ejecuta trabajos del motor sin congelar la ventana."""
import traceback
from threading import Event

from PySide6.QtCore import QThread, Signal

from ..motor.errores import Cancelado, ErrorShowcase


class Tarea(QThread):
    progreso = Signal(float, str)
    lista = Signal(object)
    fallo = Signal(str)
    pregunta = Signal(object)  # opciones para que la persona elija una

    def __init__(self, trabajo, padre=None):
        """`trabajo` recibe (progreso, cancelado) y devuelve el resultado."""
        super().__init__(padre)
        self._trabajo = trabajo
        self.cancelado = Event()
        self._respondida, self._respuesta = Event(), None

    def preguntar(self, opciones):
        """La llama el trabajo: espera, sin congelar la ventana, a que se elija una opción."""
        self._respondida.clear()
        self.pregunta.emit(opciones)
        while not self._respondida.wait(0.1):
            if self.cancelado.is_set():
                raise Cancelado()
        return self._respuesta

    def responder(self, respuesta) -> None:
        self._respuesta = respuesta
        self._respondida.set()

    def run(self):
        try:
            resultado = self._trabajo(self.progreso.emit, self.cancelado)
            if self.cancelado.is_set():
                raise Cancelado()
        except ErrorShowcase as error:
            self.fallo.emit(str(error))
        except MemoryError:
            self.fallo.emit("No alcanza la memoria. Usa un clip más corto o menos zoom.")
        except Exception as error:
            # Un error no previsto se avisa en la ventana y queda completo en la consola.
            traceback.print_exc()
            self.fallo.emit(f"Error inesperado: {error}")
        else:
            self.lista.emit(resultado)
