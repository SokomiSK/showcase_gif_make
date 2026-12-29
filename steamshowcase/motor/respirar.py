"""Función 1: hace que una imagen respire, con un bucle sin saltos."""
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .errores import Cancelado, ErrorShowcase
from .mascara import ajustar_al_pelo, rellenar_fondo, tiene_transparencia
from .equipo import exigir_memoria, trabajos
from .medios import COPIAS_CLIP, MEMORIA_MAXIMA, Clip, alto_proporcional, escalar
from .parpadeo import Ojo, Parpado, cierre
from .zonas import CARA, ancho_de_cara

# Movimientos del cuerpo: se suman entre sí, aunque sus zonas se pisen.
SUBE, BALANCEO = "sube", "balanceo"
# Piezas sueltas: donde dos se pisan, manda la última de la lista.
GIRO, PELO = "giro", "pelo"
DE_CUERPO = (SUBE, BALANCEO)

# Todas las medidas usan A, el ancho de la cara: así sirven para un primer plano y para
# un cuerpo entero, con cualquier tamaño de imagen.
# Qué control general maneja cada movimiento. Son independientes entre sí.
GENERALES = {SUBE: "respiracion", BALANCEO: "respiracion", GIRO: "cabeza", PELO: "pelo"}

SEGUNDOS_POR_CICLO = 4.0

# El vaivén suma dos ondas: (ciclos, peso, atraso de la punta en radianes). La primera sigue
# a la respiración y la otra, muy suave, evita que se vea mecánico. Con más peso en la segunda
# o más atraso, el pelo pierde el compás del cuerpo.
ONDAS_VAIVEN = ((1, 0.92, 1.1), (2, 0.12, 2.0))
DESFASE_MECHONES = 0.35  # radianes de diferencia dentro de un mismo mechón ancho
RETRASO_MECHONES = 0.6  # radianes: cada mechón suelto llega a destiempo, hasta este máximo

# --- Medidas en anchos de cara ---
SUAVIDAD = 0.125  # difuminado de los bordes de una zona
FRANJA_RECORTE = 0.22  # lo que se rellena debajo de una capa recortada: lo máximo que puede asomar
APAGADO_CORTE = 0.4  # donde el corte pasa por medio del pelo, el movimiento se apaga en esta distancia
MARGEN_FONDO = 0.2  # fondo que se reconstruye detrás de la silueta
# La cara es una pieza rígida, con este margen alrededor. Después el pelo recupera su movimiento.
MARGEN_CARA, SALIDA_CARA = 0.10, 0.15
# Para radios mayores, una reducción por dos aún deja más de 32 píxeles por sigma.
SIGMA_MAX_DIRECCION = 64


@dataclass(frozen=True)
class Capa:
    """Una zona de la imagen con su movimiento."""
    clave: str  # nombre de su máscara
    nombre: str
    tipo: str
    fuerza: float  # en % de A, salvo en el giro, que va en grados
    retraso: float  # fracción de su ciclo
    recortada: bool = False  # se mueve por encima del dibujo, sin deformar lo que tiene debajo


CAPAS_INICIALES = (
    Capa("torso", "Torso y hombros", SUBE, 3.0, 0.0),
    Capa("piernas", "Piernas y pies", BALANCEO, 1.5, 0.0),
    Capa("cabeza", "Cabeza", GIRO, 0.75, 0.03),
    Capa("pelo", "Pelo", PELO, 5.0, 0.06, recortada=True),
    # Los de adelante, junto a la cara, se mueven menos que el pelo largo.
    Capa("mechones", "Mechones delanteros", PELO, 2.0, 0.06, recortada=True))


@dataclass(frozen=True)
class General:
    """Controles generales, de 0 a 2. Multiplican la fuerza de sus capas sin tocar las demás."""
    respiracion: float = 1.0
    cabeza: float = 1.0
    pelo: float = 1.0
    parpadeo: float = 1.0  # cambia cuánto dura; con 0 no parpadea


PREAJUSTES = {"Sutil": General(0.6, 0.6, 0.5, 0.9), "Normal": General(),
              "Marcado": General(1.5, 1.5, 1.7, 1.1)}

# Fuerza y fase inicial de cada capa. El torso llega abajo cerca del segundo 1,05.
NATURAL = {"torso": (4.8, 0.39), "piernas": (0.3, 0.39), "cabeza": (0.35, 0.42),
           "pelo": (2.2, 0.45), "mechones": (1.0, 0.43)}


@dataclass(frozen=True)
class Movimiento:
    duracion: float = 4.0
    fps: int = 25
    capas: tuple[Capa, ...] = CAPAS_INICIALES
    parpadeo: bool = False
    parpadeo_momento: float = 2.5
    parpadeo_dura: float = 0.28
    general: General = field(default_factory=General)
    natural: bool = False  # distingue un Natural retocado de los ajustes de intensidad clásicos

    @property
    def cantidad(self) -> int:
        return max(2, round(self.duracion * self.fps))

    @property
    def ciclos(self) -> int:
        """Respiraciones completas dentro del bucle. Siempre un entero, para que empalme."""
        return max(1, round(self.duracion / SEGUNDOS_POR_CICLO))


def movimiento_natural(m: Movimiento) -> Movimiento:
    """Un ciclo de respiración suave y parpadeo."""
    capas = tuple(replace(c, fuerza=NATURAL[c.clave][0], retraso=NATURAL[c.clave][1]) for c in m.capas)
    return replace(m, capas=capas, duracion=2.7, fps=20, parpadeo_momento=1.05,
                   parpadeo_dura=0.64, general=General(), natural=True)


def movimiento_clasico(m: Movimiento, general: General) -> Movimiento:
    """Al salir de Natural, respeta los retoques y los ojos."""
    if not m.natural:
        return replace(m, general=general)
    base, natural = Movimiento(), movimiento_natural(m)

    def reponer(actual, preset, inicial, campos):
        return replace(actual, **{k: getattr(inicial, k) for k in campos
                                  if getattr(actual, k) == getattr(preset, k)})

    capas = tuple(reponer(c, n, inicial, ("fuerza", "retraso"))
                  for c, n, inicial in zip(m.capas, natural.capas, CAPAS_INICIALES))
    nuevo = reponer(m, natural, base, ("duracion", "fps", "parpadeo_momento", "parpadeo_dura"))
    return replace(nuevo, general=general, capas=capas, natural=False,
                   parpadeo_momento=min(nuevo.parpadeo_momento, nuevo.duracion))


class Animador:
    """Prepara una imagen una sola vez y después genera cualquier instante del bucle.

    El desplazamiento de cada píxel es una suma de campos fijos multiplicados por
    ondas del tiempo. Por eso cambiar una intensidad no obliga a recalcular nada.
    """

    def __init__(self, imagen: np.ndarray, personaje: np.ndarray, zonas: dict[str, np.ndarray],
                 ojos: tuple[Ojo, ...] = (), ancho: int | None = None,
                 capas: tuple[Capa, ...] = CAPAS_INICIALES, alto: int | None = None):
        ancho = ancho or imagen.shape[1]
        alto = alto or alto_proporcional(imagen.shape[1], imagen.shape[0], ancho)
        if not personaje.any():
            raise ErrorShowcase("La máscara del personaje está vacía. Márcalo con el pincel.")
        transparente = tiene_transparencia(imagen)
        imagen = escalar(imagen, ancho, alto)
        self.ancho, self.alto = ancho, alto
        cuerpo = _ajustar(personaje, ancho, alto)
        self._figura = np.where(cuerpo >= 0.5, 255, 0).astype(np.uint8)
        zonas = {n: _ajustar(m, ancho, alto) >= 0.5 for n, m in zonas.items()}
        self.cara = zonas.pop(CARA, np.zeros((alto, ancho), bool)) & (self._figura > 0)
        self.a, self.a_estimado = ancho_de_cara(self.cara, self._figura)
        self._suavidad = max(1.5, SUAVIDAD * self.a)
        self._rigida = self._zona_rigida()
        alfa = cv2.GaussianBlur(cuerpo, (0, 0), 0.7)
        if transparente:
            # La figura se lleva su borde suave. Lo demás, como una sombra, queda quieto.
            borde = max(2, round(0.03 * self.a))
            alfa = cv2.dilate(self._figura, np.ones((2 * borde + 1,) * 2, np.uint8)) / 255
            resto = imagen[..., 3] * (1 - alfa)
            self._fondo = np.dstack([imagen[..., :3] * resto[..., None] / 255, resto]).astype(np.float32)
            alfa = alfa * imagen[..., 3] / 255
        else:
            margen = max(4, round(MARGEN_FONDO * self.a))
            fondo = rellenar_fondo(imagen[..., :3], self._figura, margen, max(2, round(0.03 * self.a)))
            self._fondo = np.dstack([fondo, np.full((alto, ancho), 255)]).astype(np.float32)
        self._capa = np.dstack([imagen[..., :3] * alfa[..., None], alfa * 255]).astype(np.float32)
        self._imagen = imagen
        self.poner_ojos(ojos)
        self._mapa_y, self._mapa_x = np.mgrid[:alto, :ancho].astype(np.float32)
        self._rgb = imagen[..., :3]
        self._direccion = {}
        self._preparar_campos(capas, zonas)

    def poner_ojos(self, ojos: tuple[Ojo, ...]) -> None:
        """Cambiar un ojo no obliga a preparar todo lo demás."""
        self._parpados = [Parpado(o, self._imagen) for o in ojos if o.completo]

    def _nucleo(self, lado: int) -> np.ndarray:
        """Núcleo cuadrado que mide `lado` píxeles cuando la cara mide 100."""
        return np.ones((2 * max(1, round((lado - 1) / 200 * self.a)) + 1,) * 2, np.uint8)

    def _sigma(self, valor: float) -> float:
        return max(0.5, valor * self.a / 100)

    def _zona_rigida(self) -> np.ndarray:
        """1 en la cara y su margen, y 0 lejos. Ahí nada se deforma: solo acompaña a la cabeza."""
        if not self.cara.any():
            return np.zeros(self.cara.shape, np.float32)
        lejos = cv2.distanceTransform((~self.cara).astype(np.uint8), cv2.DIST_L2, 5) / self.a
        return (1 - _suave((lejos - MARGEN_CARA) / SALIDA_CARA)).astype(np.float32)

    # --- Campos de movimiento ---

    def _extender(self, zona: np.ndarray) -> np.ndarray:
        """Suaviza una zona dentro del personaje y la prolonga fuera de su silueta.

        Dividir por la figura suavizada evita que el contorno se mueva a medias,
        lo que lo deformaría.
        """
        if self._base_suave is None:
            figura = (self._figura > 0).astype(np.float32)
            self._base_suave = cv2.GaussianBlur(figura, (0, 0), self._suavidad)
            self._base_suave[self._base_suave <= 1e-3] = np.inf
        dentro = zona & (self._figura > 0)
        # Fuera del alcance del filtro el resultado ya es cero. El píxel
        # adicional evita reflejar el borde del recorte hacia el interior.
        x, y, w, h = cv2.boundingRect(dentro.view(np.uint8))
        salida = np.zeros_like(self._base_suave)
        if w:
            borde = math.ceil(4 * self._suavidad) + 1
            r = np.s_[max(0, y - borde):y + h + borde, max(0, x - borde):x + w + borde]
            cv2.GaussianBlur(dentro[r].astype(np.float32), (0, 0), self._suavidad, dst=salida[r])
            salida[r] /= self._base_suave[r]
        return salida

    def _preparar_campos(self, capas, marcadas: dict[str, np.ndarray]) -> None:
        """Calcula los términos de cada capa: (eje, onda, campo).

        El eje es 0 para x y 1 para y. La onda es la función del tiempo que multiplica al campo.
        """
        figura = self._figura > 0
        nada = np.zeros_like(figura)
        zonas = {c.clave: marcadas.get(c.clave, nada) & figura for c in capas}
        ocupado = nada
        for c in reversed(capas):
            if c.tipo not in DE_CUERPO:
                zonas[c.clave] = zonas[c.clave] & ~ocupado
                ocupado = ocupado | zonas[c.clave]
        for c in capas:
            if c.recortada:
                zonas[c.clave] = ajustar_al_pelo(self._rgb, zonas[c.clave], figura, self.a)
        capas = [c for c in capas if zonas[c.clave].any()]
        self._base_suave = None
        # Las capas de pelo comparten raíz: así dos mechones vecinos no se separan.
        pelo = nada
        for c in capas:
            if c.tipo == PELO:
                pelo = pelo | zonas[c.clave]

        self._terminos, self._giro_del_pelo = {}, {}
        self._ruido = self._retraso_pelo = None
        raiz_pelo, clave_pelo = None, None
        for c in capas:
            zona = zonas[c.clave]
            if c.tipo == SUBE:
                terminos = self._sube(zona)
            elif c.tipo == BALANCEO:
                terminos = self._balanceo(zona)
            elif c.tipo == GIRO:
                terminos = self._giro(c, capas, zonas)
            else:
                raiz = self._avance_desde_raiz(zona, pelo, capas, zonas)
                # Dos recortes con la misma raíz comparten la geometría.
                # Cada uno conserva su máscara, fuerza y retraso.
                if c.recortada and clave_pelo is not None and np.array_equal(raiz, raiz_pelo):
                    self._direccion[c.clave] = self._direccion[clave_pelo]
                    terminos = self._terminos[clave_pelo]
                else:
                    terminos = self._vaiven(zona, pelo, c, raiz)
                    if c.recortada:
                        raiz_pelo, clave_pelo = raiz, c.clave
            self._terminos[c.clave] = terminos
        del self._base_suave, self._ruido, self._retraso_pelo
        self._dejar_cara_rigida(capas, zonas)
        # Con los campos apilados, cada fotograma es un solo producto de matrices,
        # mucho más rápido que sumarlos de a uno.
        recortadas = [c for c in capas if c.recortada]
        sueltas = {c.clave for c in recortadas}
        self._pilas = _apilar({k: t for k, t in self._terminos.items() if k not in sueltas}, figura.shape)
        self._recortar(recortadas, zonas)
        del self._terminos, self._direccion, self._giro_del_pelo

    def _dejar_cara_rigida(self, capas, zonas) -> None:
        """La cara solo gira con la cabeza y se traslada con el cuerpo, sin estirarse."""
        if not self.cara.any():
            return
        filas, columnas = np.nonzero(self.cara)
        menton = filas.max(), round(columnas.mean())
        giros = [c.clave for c in capas if c.tipo == GIRO]
        propia = max(giros, key=lambda k: (zonas[k] & self.cara).sum(), default=None)
        for c in capas:
            if c.tipo in DE_CUERPO:
                # En la cara vale lo mismo que en el mentón: sube con el cuello, entera.
                self._terminos[c.clave] = [(e, o, campo + (campo[menton] - campo) * self._rigida)
                                           for e, o, campo in self._terminos[c.clave]]
            elif c.clave != propia:
                self._terminos[c.clave] = [(e, o, campo * (1 - self._rigida))
                                           for e, o, campo in self._terminos[c.clave]]

    # --- Capas recortadas ---

    def _recortar(self, capas, zonas) -> None:
        """Separa cada capa del dibujo y rellena lo que tapaba."""
        self._delante = []
        if not capas:
            return
        original = self._capa.copy()
        # Un poco de más se lleva la línea de contorno junto con el pelo.
        mascaras = {c.clave: cv2.dilate(zonas[c.clave].astype(np.uint8), self._nucleo(3)) & (self._figura > 0) for c in capas}
        todas = np.zeros_like(self._figura)
        for m in mascaras.values():
            todas |= m.astype(np.uint8)
        franja = max(4, round(FRANJA_RECORTE * self.a))
        # Se rellena con lo más cercano que no sea pelo: piel sobre la cara, vacío en la silueta.
        # Bien adentro queda el pelo original, por si dos mechones se separan.
        fuente = _copiar_cercano(original, cv2.dilate(todas, self._nucleo(5)) == 0, self._sigma(1.5))
        orilla = (todas > 0) & (cv2.distanceTransform(todas, cv2.DIST_L2, 5) <= franja)
        # Junto a un corte por medio del pelo casi no hay movimiento: rellenar ahí dejaría una línea.
        apagados = {c.clave: self._apagado(c.clave, zonas[c.clave], todas) for c in capas}
        for apagado in apagados.values():
            orilla &= apagado > 0.1
        self._capa[orilla] = fuente[orilla]

        for c in capas:
            mascara = mascaras[c.clave].astype(np.float32)
            suave = cv2.GaussianBlur(mascara, (0, 0), self._sigma(0.6))
            pixeles = original * suave[..., None]
            # Solo se procesa el recuadro por donde puede pasar la capa.
            y, x = np.nonzero(pixeles[..., 3] > 0)
            m = 3 * franja
            cuadro = np.s_[max(0, y.min() - m):y.max() + m + 1, max(0, x.min() - m):x.max() + m + 1]
            quieto = apagados[c.clave]
            terminos = {c.clave: [(e, o, campo[cuadro] * quieto[cuadro]) for e, o, campo in self._terminos[c.clave]]}
            # Además hereda el giro de la cabeza, también donde pasa por delante del cuerpo.
            for clave, giro in self._giro_del_pelo.items():
                terminos[clave] = [(e, o, campo[cuadro]) for e, o, campo in giro]
            self._delante.append((cuadro, pixeles.astype(np.float32, copy=False), _apilar(terminos, quieto[cuadro].shape)))

    def _apagado(self, clave, zona, todas) -> np.ndarray:
        """0 donde el corte atraviesa el mechón y del otro lado sigue el mismo pelo.

        Así una punta que quedó sin pintar no se desprende del resto.
        """
        quieto = np.ones(zona.shape, np.float32)
        if clave not in self._direccion:
            return quieto
        # Solo buscamos costuras dentro del mechón. Se incluye el alcance de
        # los desenfoques, las dilataciones y el gradiente alrededor del borde.
        x0, y0, ancho, alto = cv2.boundingRect(zona.view(np.uint8))
        margen = math.ceil(4 * self._sigma(3)) + 5
        cuadro = np.s_[max(0, y0 - margen):y0 + alto + margen, max(0, x0 - margen):x0 + ancho + margen]
        zona = zona[cuadro]
        lab = cv2.cvtColor(self._rgb[cuadro].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        lab[..., 0] *= 0.5
        afuera = (self._figura[cuadro] > 0) & (todas[cuadro] == 0)

        def color_cercano(parte):
            peso = cv2.GaussianBlur(parte.astype(np.float32), (0, 0), self._sigma(2.5))
            return cv2.GaussianBlur(lab * parte[..., None], (0, 0), self._sigma(2.5)) / np.maximum(peso, 1e-3)[..., None]

        parecido = np.linalg.norm(color_cercano(zona) - color_cercano(afuera), axis=2) < 14
        # En los costados el pelo resbala sobre el de atrás sin romperse: solo importa la punta.
        suave = cv2.GaussianBlur(zona.astype(np.float32), (0, 0), self._sigma(3))
        gx, gy = (cv2.Sobel(suave, cv2.CV_32F, *eje) for eje in ((1, 0), (0, 1)))
        x, y = (eje[cuadro] for eje in self._direccion[clave])
        hacia_la_punta = -(gx * x + gy * y) > 0.5 * np.hypot(gx, gy) + 1e-6
        # La capa se recorta con un borde de más: hay que cruzarlo y entrar al menos 2 píxeles.
        junto = cv2.dilate(cv2.dilate(afuera.astype(np.uint8), self._nucleo(3)), np.ones((5, 5), np.uint8))
        junto = cv2.dilate(junto, self._nucleo(5)) > 0
        costura = (zona & junto & parecido & hacia_la_punta).astype(np.uint8)
        # Un píxel suelto no es una costura. Las verdaderas se alargan hasta cubrir sus esquinas.
        costura = cv2.morphologyEx(costura, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        if not costura.any():
            return quieto
        # La distancia sí se prolonga fuera del recorte.
        completa = np.zeros_like(todas)
        completa[cuadro] = cv2.dilate(costura, self._nucleo(9))
        lejos = cv2.distanceTransform(1 - completa, cv2.DIST_L2, 5)
        return _suave(np.clip(lejos / (APAGADO_CORTE * self.a), 0, 1)).astype(np.float32)

    def _superponer(self, junto, capas, mapa_x, mapa_y, factores, region) -> None:
        for cuadro, pixeles, pilas in capas:
            local = tuple(slice(s.start - r.start, s.stop - r.start) for s, r in zip(cuadro, region))
            px, py = _sumar(pilas, factores, mapa_x[local].shape)
            np.subtract(mapa_x[local], px, out=px)
            np.subtract(mapa_y[local], py, out=py)
            movida = cv2.remap(pixeles, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            _mezclar(movida, junto[local], junto[local])

    def _sube(self, zona):
        """1 desde el pecho hacia arriba y 0 en la cadera.

        Lo que está más arriba sube igual que los hombros, para que el cuello no se estire.
        """
        filas = np.flatnonzero(zona.any(1))
        arriba, abajo = filas[0], filas[-1] + 1
        plena = arriba + 0.35 * (abajo - arriba)
        return [(1, "respira", -_suave((abajo - self._mapa_y) / max(abajo - plena, 1)))]

    def _balanceo(self, zona):
        """0 en los pies y 1 desde la cadera hacia arriba.

        Todo el cuerpo acompaña a la cadera, para que no se corte en la cintura.
        """
        filas = np.flatnonzero(zona.any(1))
        arriba, abajo = filas[0], filas[-1] + 1
        # El último tramo queda apoyado: los pies no se deslizan por el piso.
        apoyo = abajo - 0.15 * (abajo - arriba)
        return [(0, "seno", _suave((apoyo - self._mapa_y) / max(apoyo - arriba, 1)))]

    def _giro(self, capa, capas, zonas):
        """Giro apoyado en el borde de abajo, como una cabeza sobre el cuello."""
        zona = zonas[capa.clave]
        filas = np.flatnonzero(zona.any(1))
        base = zona[filas[-max(1, len(filas) // 8):]]
        cuello_x, cuello_y = np.flatnonzero(base.any(0)).mean(), filas[-1]
        giran, unica = zona.copy(), sum(c.tipo == GIRO for c in capas) == 1
        # El pelo gira con la cabeza. Si hay varias, cada una lleva solo el que la toca.
        for c in capas:
            if c.tipo == PELO:
                for parte in _partes(zonas[c.clave]):
                    if unica or (parte & self._agrandar(zona)).any():
                        giran |= parte
        x, y = -(self._mapa_y - cuello_y), self._mapa_x - cuello_x
        # El pelo recortado gira por su cuenta: así no arrastra lo que tiene detrás.
        sueltas = np.zeros_like(giran)
        for c in capas:
            if c.recortada:
                sueltas |= zonas[c.clave]
        peso = self._extender(giran & (~sueltas | zona))
        if (zona & self.cara).any():
            peso = np.maximum(peso, self._rigida)
        if (giran & sueltas & ~zona).any():
            extra = np.maximum(self._extender(giran) - peso, 0)
            if extra.max() > 1e-3:
                self._giro_del_pelo[capa.clave] = [(0, "seno", x * extra), (1, "seno", y * extra)]
        return [(0, "seno", x * peso), (1, "seno", y * peso)]

    def _agrandar(self, zona: np.ndarray) -> np.ndarray:
        lado = 2 * max(2, round(self._suavidad / 2)) + 1
        return cv2.dilate(zona.astype(np.uint8), np.ones((lado, lado), np.uint8)) > 0

    def _vaiven(self, zona, familia, capa, raiz):
        """Onda que nace en la raíz y viaja hasta la punta.

        `familia` es todo lo que cuelga de la misma raíz e incluye a la zona.
        """
        nx, ny = self._costado(raiz, familia)
        self._direccion[capa.clave] = -ny, nx  # de la raíz a la punta
        # Proyectar un viento casi horizontal evita que un mechón se estire a lo largo.
        # Va hacia el mismo lado para todos, y hacia arriba al tomar aire.
        viento = nx - 0.45 * ny
        nx, ny = nx * viento, ny * viento

        # El mismo viento llega a todas las capas. Cada mechón mantiene su
        # propio retraso y la onda viaja desde su raíz hasta su punta.
        if self._ruido is None:
            celda = max(1, round(self.a / 15))
            forma = (self.alto // celda + 2, self.ancho // celda + 2)
            ruido = np.random.default_rng(7).normal(size=forma).astype(np.float32)
            ruido = cv2.GaussianBlur(ruido, (0, 0), max(1.0, 0.35 * self.a / celda))
            ruido = cv2.resize(ruido / max(ruido.std(), 1e-6), (self.ancho, self.alto), interpolation=cv2.INTER_CUBIC)
            self._ruido = np.clip(ruido, -1.5, 1.5) * DESFASE_MECHONES
        if self._retraso_pelo is None:
            self._retraso_pelo = self._retraso_propio(familia)
        desfase = self._ruido * raiz + self._retraso_pelo

        # Una capa recortada se mueve entera: no hace falta apagarla en los bordes.
        fuerza = raiz * (2 - raiz)
        if not capa.recortada:
            fuerza = fuerza * self._extender(zona)
        cuerpo = (self._figura > 0) & ~familia
        if not capa.recortada and cuerpo.any():
            # Sobre la cara se mueve menos, para no arrastrar los ojos.
            distancia = cv2.distanceTransform((~cuerpo).astype(np.uint8), cv2.DIST_L2, 5)
            fuerza = fuerza * (0.45 + 0.55 * _suave(distancia / (3 * self._suavidad)))
        terminos = []
        for ciclos, peso, atraso in ONDAS_VAIVEN:
            fase = atraso * raiz + ciclos * desfase
            seno, coseno = fuerza * peso * np.cos(fase), -fuerza * peso * np.sin(fase)
            for eje, n in ((0, nx), (1, ny)):
                terminos += [(eje, f"seno{ciclos}", seno * n), (eje, f"coseno{ciclos}", coseno * n)]
        return terminos

    def _retraso_propio(self, familia) -> np.ndarray:
        """Un retraso distinto para cada mechón suelto. En la raíz no se nota: ahí no hay vaivén."""
        partes = _partes(familia)
        if len(partes) < 2:
            return np.zeros(familia.shape, np.float32)
        retraso, todas = np.zeros(familia.shape, np.float32), np.zeros_like(familia)
        for n, parte in enumerate(partes, 1):
            # Con la proporción áurea, los valores quedan repartidos sin repetirse.
            retraso[parte] = RETRASO_MECHONES * (n * 0.618 % 1)
            todas |= parte
        return _valor_cercano(retraso, todas)

    def _costado(self, avance, zona):
        """Dirección perpendicular al mechón en cada punto."""
        gx, gy = (cv2.Sobel(avance, cv2.CV_32F, *eje) for eje in ((1, 0), (0, 1)))
        # Solo sirve el interior: en la punta y en los bordes el avance deja de crecer.
        util = cv2.erode(zona.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        util &= (avance > 0.03) & (avance < 0.93)
        # Se prueba primero un promedio local y se completa con uno más amplio donde falta.
        gx *= util
        gy *= util
        x, y = (_promediar_direccion(g, self._suavidad) for g in (gx, gy))
        largo = np.hypot(x, y)
        quieto = largo < 1e-12
        largo[quieto] = 1
        # Sin datos, se supone que cuelga hacia abajo.
        return np.where(quieto, 1, y / largo), np.where(quieto, 0, -x / largo)

    def _avance_desde_raiz(self, zona, familia, capas, zonas):
        """0 en la raíz y 1 en la punta, medido por dentro del mechón."""
        avance = np.zeros((self.alto, self.ancho), np.float32)
        cabeza = next((zonas[c.clave] for c in capas if c.tipo == GIRO), None)
        for conjunto in _partes(familia):
            if not (conjunto & zona).any():
                continue
            y, x = np.nonzero(conjunto)
            # Nace en la coronilla. Sin cabeza marcada, en su parte más alta.
            if cabeza is not None:
                # A la cabeza se le restó lo que tapa el pelo, así que se miran juntos.
                fy, fx = np.nonzero(cabeza)
                cx = fx.mean()
                encima = np.flatnonzero((cabeza | familia)[:, int(cx)])
                cy = encima[0] + 0.2 * (fy.max() - encima[0])
            else:
                cx, cy = x[y <= y.min() + 1].mean(), y.min()
            cerca = np.hypot(x - cx, y - cy)
            semilla = np.zeros_like(conjunto)
            borde = cerca <= cerca.min() + max(2, self._suavidad / 2)
            semilla[y[borde], x[borde]] = True
            camino = _distancia_por_dentro(conjunto, semilla)
            avance[conjunto] = np.clip(camino[conjunto] / max(np.percentile(camino[conjunto], 95), 1), 0, 1)
        # Fuera del mechón se copia el valor más cercano, porque su borde también se mueve.
        fuera = (avance == 0) & ~familia
        return cv2.GaussianBlur(_valor_cercano(avance, ~fuera), (0, 0), self._suavidad / 2)

    # --- Fotogramas ---

    def desplazamiento(self, avance: float, m: Movimiento) -> tuple[np.ndarray, np.ndarray]:
        """Píxeles que se mueve cada punto, sin contar las capas recortadas.

        `avance` va de 0 a 1 en todo el bucle.
        """
        return _sumar(self._pilas, self._factores(avance, m), (self.alto, self.ancho))

    def _fuerza(self, capa: Capa, m: Movimiento) -> float:
        general = getattr(m.general, GENERALES[capa.tipo])
        return general * (math.radians(capa.fuerza) if capa.tipo == GIRO else capa.fuerza / 100 * self.a)

    def _factores(self, avance: float, m: Movimiento) -> dict:
        """Cuánto vale cada onda de cada capa en este instante."""
        factores = {}
        for capa in m.capas:
            fase = 2 * math.pi * (m.ciclos * avance - capa.retraso)
            fuerza = self._fuerza(capa, m)
            # Todo llega a su punto más alto junto con los hombros: por eso el vaivén
            # arranca un cuarto de ciclo después que la respiración.
            compas = fase - math.pi / 2
            ondas = {"seno": math.sin(compas), "respira": (1 - math.cos(fase)) / 2}
            for ciclos, *_ in ONDAS_VAIVEN:
                ondas[f"seno{ciclos}"], ondas[f"coseno{ciclos}"] = math.sin(ciclos * compas), math.cos(ciclos * compas)
            factores.update({(capa.clave, onda): fuerza * valor for onda, valor in ondas.items()})
        return factores

    def fotograma(self, avance: float, m: Movimiento, mitad=False) -> np.ndarray:
        """Con `mitad`, lo entrega a la mitad del tamaño y con los bordes más limpios."""
        return self._dibujar(avance, m, mitad, np.s_[0:self.alto, 0:self.ancho])

    def _dibujar(self, avance, m, mitad, region):
        capa = self._capa
        cerrado = 0.0
        if m.parpadeo and self._parpados:
            cerrado = cierre(avance * m.duracion, m.parpadeo_momento,
                             m.parpadeo_dura * m.general.parpadeo, m.duracion)
        if cerrado > 0:
            # Se dibuja antes de deformar, para que el párpado siga a la cabeza.
            capa = capa.copy()
            for parpado in self._parpados:
                parpado.dibujar(capa, cerrado)
        factores = self._factores(avance, m)
        dx, dy = _sumar(self._pilas, factores, (self.alto, self.ancho))
        # El cuerpo y cada recorte leen el mismo mapa base. Reutilizar los
        # dos búferes privados de este cuadro deja intactos los mapas comunes.
        mapa_x, mapa_y = dx[region], dy[region]
        np.subtract(self._mapa_x[region], mapa_x, out=mapa_x)
        np.subtract(self._mapa_y[region], mapa_y, out=mapa_y)
        movida = cv2.remap(capa, mapa_x, mapa_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        fondo = self._fondo[region]
        _mezclar(movida, fondo, movida)
        self._superponer(movida, self._delante, mapa_x, mapa_y, factores, region)
        if mitad:
            movida = np.ascontiguousarray(_reducir_a_la_mitad(movida))
        # COLOR_GRAY2RGBA deja el factor del canal alfa a 1.
        alfa = cv2.extractChannel(movida, 3)
        movida *= cv2.cvtColor(255 / np.clip(alfa, 1, 255), cv2.COLOR_GRAY2RGBA)
        return cv2.add(movida, 0, dtype=cv2.CV_8U)

    def _region_animada(self, m: Movimiento, mitad: bool):
        """Recuadro que puede cambiar durante el bucle, incluidos los bordes de los filtros."""
        cambia = np.zeros((self.alto, self.ancho), bool)
        # Todas las ondas tienen amplitud <= 1. La suma de los máximos cubre
        # incluso los movimientos que coinciden en un mismo punto.
        fuerzas = {c.clave: abs(self._fuerza(c, m)) for c in m.capas}
        margenes = []
        for indices, pila in self._pilas:
            recorrido = 0.0
            for (clave, _), campo in zip(indices, pila):
                if fuerzas.get(clave, 0):
                    cambia |= campo.reshape(cambia.shape) != 0
                    recorrido += fuerzas[clave] * np.abs(campo).max()
            margenes.append(math.ceil(recorrido) + 2)  # interpolación cúbica
        # Fuera de la figura ampliada el remapeo solo puede leer transparente.
        x, y, w, h = cv2.boundingRect((self._capa[..., 3] > 0).view(np.uint8))
        mx, my = margenes
        cambia[:max(0, y - my)] = cambia[y + h + my:] = False
        cambia[:, :max(0, x - mx)] = cambia[:, x + w + mx:] = False
        if m.parpadeo:
            for parpado in self._parpados:
                cambia[parpado.cuadro] = True
        for cuadro, _, _ in self._delante:
            cambia[cuadro] = True
        x, y, w, h = cv2.boundingRect(cambia.view(np.uint8))
        if not w:
            return None
        if not mitad:
            region = np.s_[y:y + h, x:x + w]
            return region, region, np.s_[:, :]

        # Lanczos usa seis píxeles vecinos. Hay que ampliar tanto la zona
        # afectada como la entrada del filtro y conservar la fase de muestreo.
        def limites(inicio, fin, lado):
            a, b = max(0, inicio - 6) // 2, min(lado, fin + 7) // 2
            previo, siguiente = max(0, a - 3), min(lado // 2, b + 3)
            return slice(2 * previo, 2 * siguiente), slice(a, b), slice(a - previo, b - previo)

        return tuple(zip(limites(y, y + h, self.alto), limites(x, x + w, self.ancho)))

    def animar(self, m: Movimiento, progreso=lambda f, t: None, cancelado=None, mitad=False) -> Clip:
        alto, ancho = (self.alto // 2, self.ancho // 2) if mitad else (self.alto, self.ancho)
        if m.cantidad * alto * ancho * 4 > MEMORIA_MAXIMA:
            raise ErrorShowcase("La animación no cabe en memoria. Baja la duración o los FPS.")
        if cancelado is not None and cancelado.is_set():
            raise Cancelado()
        exigir_memoria(COPIAS_CLIP * m.cantidad * alto * ancho * 4, " o baja la duración o los FPS")
        cuadros = np.empty((m.cantidad, alto, ancho, 4), np.uint8)
        # El primer cuadro guarda el fondo y las partes quietas, ya filtradas.
        cuadros[0] = self.fotograma(0, m, mitad)
        progreso(1 / m.cantidad, "Animando")
        region = self._region_animada(m, mitad)

        def crear(i):
            if cancelado is not None and cancelado.is_set():
                raise Cancelado()
            if not region:
                cuadros[i] = cuadros[0]
                return
            entrada, destino, interior = region
            if destino != np.s_[0:alto, 0:ancho]:
                cuadros[i] = cuadros[0]
            movida = self._dibujar(i / m.cantidad, m, mitad, entrada)
            cuadros[i][destino] = movida[interior]

        # OpenCV ya reparte los filtros entre núcleos. Más cuadros en paralelo
        # compiten por el ancho de banda de memoria y disparan el consumo de CPU.
        with ThreadPoolExecutor(trabajos(3)) as grupo:
            for hechos, _ in enumerate(grupo.map(crear, range(1, m.cantidad)), 2):
                progreso(hechos / m.cantidad, "Animando")
        return Clip(cuadros, m.fps)


def _mezclar(frente, fondo, destino):
    """RGBA premultiplicado. Por franjas para no copiar cuatro veces el alfa del lienzo entero."""
    for i in range(0, len(frente), 64):
        filas = slice(i, i + 64)
        alfa = cv2.extractChannel(frente[filas], 3)
        visible = 1 - np.clip(alfa, 0, 255) / 255
        resto = cv2.merge((visible,) * 4)
        resto *= fondo[filas]
        np.add(frente[filas], resto, out=destino[filas])


def _promediar_direccion(gradiente: np.ndarray, suavidad: float) -> np.ndarray:
    """Combina las tres escalas del mechón sin aplicar filtros gigantes al lienzo."""
    resultado = np.zeros_like(gradiente)
    medidas = []
    escala, acumulada = 1, 0
    for radio, peso in ((1.5, 1.0), (5, 1e-2), (15, 1e-4)):
        # Cada reducción y ampliación aporta una varianza de 1 a su escala.
        # Se descuenta del desenfoque y se reutiliza la reducción para el siguiente radio.
        varianza = (suavidad * radio) ** 2 - acumulada
        while varianza > (SIGMA_MAX_DIRECCION * escala) ** 2 and min(gradiente.shape) > 1:
            medidas.append(gradiente.shape[1::-1])
            gradiente = cv2.pyrDown(gradiente)
            acumulada += 2 * escala ** 2
            varianza -= 2 * escala ** 2
            escala *= 2
        sigma = math.sqrt(varianza) / escala
        if not medidas:
            # A resolución completa el gradiente solo ocupa el interior del
            # mechón. El núcleo gaussiano float alcanza cuatro sigmas por lado.
            x, y, w, h = cv2.boundingRect((gradiente != 0).view(np.uint8))
            if not w:
                return resultado
            borde = math.ceil(4 * sigma) + 1
            zona = np.s_[max(0, y - borde):y + h + borde, max(0, x - borde):x + w + borde]
            resultado[zona] += peso * cv2.GaussianBlur(gradiente[zona], (0, 0), sigma)
            continue
        campo = cv2.GaussianBlur(gradiente, (0, 0), sigma)
        for medida in reversed(medidas):
            campo = cv2.pyrUp(campo, dstsize=medida)
        resultado += peso * campo
    return resultado


def _ajustar(mascara: np.ndarray, ancho: int, alto: int) -> np.ndarray:
    modo = cv2.INTER_AREA if ancho < mascara.shape[1] else cv2.INTER_CUBIC
    return np.clip(cv2.resize(mascara.astype(np.float32) / 255, (ancho, alto), interpolation=modo), 0, 1)


def _apilar(terminos: dict, forma: tuple) -> list:
    """Una matriz por eje, con un campo en cada fila."""
    pilas = []
    for eje in (0, 1):
        filas = [(clave, onda, campo) for clave, ts in terminos.items() for e, onda, campo in ts if e == eje]
        pila = np.empty((len(filas), math.prod(forma)), np.float32)
        for i, (_, _, campo) in enumerate(filas):
            pila[i] = campo.ravel()
        pilas.append(([(clave, onda) for clave, onda, _ in filas], pila))
    return pilas


def _sumar(pilas: list, factores: dict, forma: tuple) -> tuple[np.ndarray, np.ndarray]:
    ejes = []
    for indices, pila in pilas:
        pesos = np.array([factores.get(i, 0) for i in indices], np.float32)
        ejes.append((pesos @ pila).reshape(forma))
    return ejes[0], ejes[1]


def _valor_cercano(datos: np.ndarray, validos: np.ndarray) -> np.ndarray:
    """Cada píxel no válido toma el valor del válido más cercano."""
    _, etiquetas = cv2.distanceTransformWithLabels((~validos).astype(np.uint8), cv2.DIST_L2, 5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    valores = np.zeros((etiquetas.max() + 1, *datos.shape[2:]), datos.dtype)
    valores[etiquetas[validos]] = datos[validos]
    return valores[etiquetas]


def _copiar_cercano(pixeles: np.ndarray, validos: np.ndarray, suavidad: float) -> np.ndarray:
    """Rellena los píxeles no válidos con el válido más cercano."""
    if not validos.any():
        return pixeles
    # El desenfoque borra las rayas que deja copiar un solo píxel.
    copia = cv2.GaussianBlur(_valor_cercano(pixeles, validos), (0, 0), suavidad)
    return np.where(validos[..., None], pixeles, copia)


def _nucleo_lanczos() -> np.ndarray:
    d = np.arange(-5, 7) - 0.5  # distancia de cada píxel grande al centro del chico
    nucleo = np.sinc(d / 2) * np.sinc(d / 6)
    return (nucleo / nucleo.sum()).astype(np.float32)


LANCZOS = _nucleo_lanczos()


def _reducir_a_la_mitad(imagen: np.ndarray) -> np.ndarray:
    """Lanczos de verdad: cv2.resize con INTER_LANCZOS4 no filtra al achicar y deja dientes."""
    return cv2.sepFilter2D(imagen, -1, LANCZOS, LANCZOS, anchor=(5, 5), borderType=cv2.BORDER_REFLECT)[::2, ::2]


def _distancia_por_dentro(zona: np.ndarray, semilla: np.ndarray) -> np.ndarray:
    """Largo del camino desde la semilla sin salir de la zona, en píxeles.

    Se avanza de a un píxel en una copia chica, que alcanza y es rápida.
    """
    alto, ancho = zona.shape
    k = min(1.0, 200 / max(alto, ancho))
    chico = (max(1, round(ancho * k)), max(1, round(alto * k)))
    dentro = (cv2.resize(zona.astype(np.float32), chico, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    frente = (cv2.resize(semilla.astype(np.float32), chico, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    pasos = np.zeros(dentro.shape, np.float32)
    # Alternar cruz y cuadrado aproxima un círculo.
    nucleos = [cv2.getStructuringElement(f, (3, 3)) for f in (cv2.MORPH_CROSS, cv2.MORPH_RECT)]
    paso = 0
    while True:
        paso += 1
        nuevo = cv2.dilate(frente, nucleos[paso % 2]) & dentro
        agregado = nuevo > frente
        if not agregado.any():
            break
        pasos[agregado] = paso
        frente = nuevo
    # Afuera se copia el valor más cercano, para que al agrandar no se cuelen ceros en el borde.
    _, etiquetas = cv2.distanceTransformWithLabels(1 - frente, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    valores = np.zeros(etiquetas.max() + 1, np.float32)
    valores[etiquetas[frente > 0]] = pasos[frente > 0]
    return cv2.resize(valores[etiquetas], (ancho, alto), interpolation=cv2.INTER_LINEAR) / k


def _suave(v: np.ndarray) -> np.ndarray:
    """Pasa de 0 a 1 sin quiebres."""
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _partes(zona: np.ndarray) -> list[np.ndarray]:
    """Separa una zona en sus manchas, sin contar las diminutas."""
    cantidad, etiquetas, datos, _ = cv2.connectedComponentsWithStats(zona.astype(np.uint8))
    minimo = max(9, zona.size * 0.0001)
    return [etiquetas == i for i in range(1, cantidad) if datos[i, cv2.CC_STAT_AREA] >= minimo]
