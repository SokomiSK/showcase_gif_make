class ErrorShowcase(Exception):
    """Error esperable, con un mensaje que se puede mostrar tal cual al usuario."""


class Cancelado(ErrorShowcase):
    def __init__(self):
        super().__init__("Proceso cancelado.")


class NecesitaPermiso(ErrorShowcase):
    """Para entrar en el peso hay que bajar de la calidad mínima, y eso lo decide la persona."""
