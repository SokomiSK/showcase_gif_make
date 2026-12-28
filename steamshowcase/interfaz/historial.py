"""Deshacer y rehacer sobre estados inmutables."""


PASOS_MAXIMOS = 60  # cada estado puede llevar máscaras, así que se acota la memoria


class Historial:
    def __init__(self, estado):
        self._estados, self._actual = [estado], 0

    @property
    def estado(self):
        return self._estados[self._actual]

    @property
    def puede_deshacer(self) -> bool:
        return self._actual > 0

    @property
    def puede_rehacer(self) -> bool:
        return self._actual < len(self._estados) - 1

    def guardar(self, estado) -> None:
        if estado != self.estado:
            # Un cambio nuevo descarta lo que se había deshecho.
            self._estados[self._actual + 1:] = [estado]
            del self._estados[:-PASOS_MAXIMOS]
            self._actual = len(self._estados) - 1

    def deshacer(self):
        self._actual = max(0, self._actual - 1)
        return self.estado

    def rehacer(self):
        self._actual = min(len(self._estados) - 1, self._actual + 1)
        return self.estado
