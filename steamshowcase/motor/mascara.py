"""Separa al personaje del fondo."""
import cv2
import numpy as np

from .colores import dividir_colores

LADO_GRABCUT = 600  # GrabCut es lento en imágenes grandes
LADO_CONTORNO = 800
PARECIDO_COLOR = 11  # distancia en Lab entre dos tonos del mismo pelo


def tiene_transparencia(imagen: np.ndarray) -> bool:
    return bool((imagen[..., 3] < 128).mean() > 0.005)


def es_piel(rgb: np.ndarray) -> np.ndarray:
    """Tonos de piel, de claros a oscuros. En YCrCb caen todos en una misma zona."""
    y, cr, cb = np.moveaxis(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb), 2, 0)
    return (y > 70) & (cr >= 134) & (cr <= 178) & (cb >= 80) & (cb <= 130)


def _fondo_liso(rgb: np.ndarray) -> np.ndarray | None:
    """Máscara de la figura si el fondo es de un solo color, como el blanco. Si no, None."""
    bordes = np.concatenate([rgb[0], rgb[: len(rgb) // 2, 0], rgb[: len(rgb) // 2, -1]]).astype(int)
    color = np.median(bordes, 0)
    if (np.abs(bordes - color).max(1) <= 10).mean() < 0.9:
        return None
    parecido = (np.abs(rgb.astype(int) - color).max(2) <= 14).astype(np.uint8)
    # Solo es fondo lo que llega hasta el borde: un ojo o un diente blanco no lo toca.
    _, etiquetas = cv2.connectedComponents(parecido, connectivity=4)
    orilla = np.concatenate([etiquetas[0], etiquetas[-1], etiquetas[:, 0], etiquetas[:, -1]])
    fondo = np.isin(etiquetas, np.unique(orilla[orilla > 0]))
    figura = np.where(fondo, 0, 255).astype(np.uint8)
    # Quita el ruido suelto que deja la compresión JPG.
    cantidad, etiquetas, datos, _ = cv2.connectedComponentsWithStats(figura)
    for i in range(1, cantidad):
        if datos[i, cv2.CC_STAT_AREA] < figura.size * 0.0001:
            figura[etiquetas == i] = 0
    return figura if 0.01 < (figura > 0).mean() < 0.97 else None


def _marcar_cuerpo(marcas: np.ndarray, cara) -> None:
    """Punto de partida para GrabCut: la cara es segura y el cuerpo se supone debajo."""
    h, w = marcas.shape
    a = cara.ancho * w
    cx, cy = (cara.x + cara.ancho / 2) * w, (cara.y + cara.alto / 2) * h

    def ovalo(x, y, rx, ry, valor):
        cv2.ellipse(marcas, (int(x), int(y)), (max(1, int(rx)), max(1, int(ry))), 0, 0, 360, int(valor), -1)

    ovalo(cx, cy + 3.2 * a, 1.1 * a, 3.4 * a, cv2.GC_PR_FGD)
    ovalo(cx, cy - 0.15 * a, 0.85 * a, 0.95 * a, cv2.GC_PR_FGD)
    ovalo(cx, cy, 0.4 * a, 0.42 * cara.alto * h, cv2.GC_FGD)


def _grabcut(rgb: np.ndarray, marcas: np.ndarray, vueltas: int) -> np.ndarray:
    """Figura de 0 o 1 a partir de las marcas. Sin contraste entre marcas, las deja como están."""
    figura = np.isin(marcas, (cv2.GC_FGD, cv2.GC_PR_FGD))
    if min(figura.sum(), (~figura).sum()) >= 20:
        cv2.setRNGSeed(1)  # misma imagen, misma propuesta
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), marcas, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    vueltas, cv2.GC_INIT_WITH_MASK)
        figura = np.isin(marcas, (cv2.GC_FGD, cv2.GC_PR_FGD))
    return figura.astype(np.uint8)


def _alisar(mascara: np.ndarray) -> np.ndarray:
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(cv2.morphologyEx(mascara, cv2.MORPH_OPEN, nucleo), cv2.MORPH_CLOSE, nucleo)


def _sin_manchas(mascara: np.ndarray) -> np.ndarray:
    """Conserva la figura principal y descarta las manchas sueltas."""
    _, etiquetas, datos, _ = cv2.connectedComponentsWithStats(mascara)
    areas = datos[:, cv2.CC_STAT_AREA].copy()
    areas[0] = 0
    return ((areas >= max(1, areas.max() * 0.05))[etiquetas]).astype(np.uint8)


def figura_exacta(imagen: np.ndarray) -> np.ndarray | None:
    """La figura si la imagen ya la trae separada: fondo transparente o de un solo color."""
    if tiene_transparencia(imagen):
        return np.where(imagen[..., 3] >= 128, 255, 0).astype(np.uint8)
    return _fondo_liso(imagen[..., :3])


def _reducir(rgb: np.ndarray, lado: int) -> np.ndarray:
    alto, ancho = rgb.shape[:2]
    escala = min(1.0, lado / max(alto, ancho))
    return cv2.resize(rgb, (max(1, round(ancho * escala)), max(1, round(alto * escala))), interpolation=cv2.INTER_AREA)


def proponer_personaje(imagen: np.ndarray, cara=None) -> np.ndarray:
    """Primera propuesta de máscara (0 o 255), para corregir después con el pincel."""
    figura = figura_exacta(imagen)
    if figura is not None:
        return figura
    alto, ancho = imagen.shape[:2]
    chica = _reducir(imagen[..., :3], LADO_GRABCUT)
    h, w = chica.shape[:2]
    # Los costados y las esquinas de arriba suelen ser fondo. Abajo no se supone nada,
    # porque el cuerpo suele salir de cuadro.
    marcas = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    if cara is None:  # sin cara, el personaje se supone al centro
        cv2.ellipse(marcas, (w // 2, int(h * 0.6)), (int(w * 0.36), int(h * 0.55)), 0, 0, 360, int(cv2.GC_PR_FGD), -1)
    else:
        _marcar_cuerpo(marcas, cara)
    borde = max(1, round(w * 0.02))
    marcas[:h // 2, :borde] = marcas[:h // 2, -borde:] = cv2.GC_BGD
    mascara = _sin_manchas(_alisar(_grabcut(chica, marcas, 6))) * 255
    # Los ojos y otros detalles oscuros se confunden con el fondo: se tapan los huecos
    # chicos y encerrados. Uno grande puede ser fondo real, como el que deja un brazo.
    cantidad, etiquetas, datos, _ = cv2.connectedComponentsWithStats(255 - mascara)
    for i in range(1, cantidad):
        x, y, a, b, area = datos[i]
        if area < h * w * 0.01 and x > 0 and y > 0 and x + a < w and y + b < h:
            mascara[etiquetas == i] = 255
    grande = cv2.resize(mascara, (ancho, alto), interpolation=cv2.INTER_CUBIC)
    return np.where(grande >= 128, 255, 0).astype(np.uint8)


def _piezas(rgb: np.ndarray) -> np.ndarray:
    """Número de pieza de cada píxel. En un dibujo, cada color plano queda cerrado por líneas."""
    suave = cv2.GaussianBlur(rgb, (3, 3), 0)
    cambio = np.maximum(np.abs(cv2.Sobel(suave, cv2.CV_32F, 1, 0)), np.abs(cv2.Sobel(suave, cv2.CV_32F, 0, 1))).max(2)
    centros = cv2.distanceTransform((cambio < 30).astype(np.uint8), cv2.DIST_L2, 3) > 1.5
    _, semillas = cv2.connectedComponents(centros.astype(np.uint8))
    return np.maximum(cv2.watershed(rgb, semillas.astype(np.int32)), 0)  # 0 son las líneas


def completar_figura(rgb: np.ndarray, figura: np.ndarray, pelo: np.ndarray, a: float) -> np.ndarray:
    """Agrega a la figura lo que GrabCut suele perder: lazos, puntas y pelo del color del fondo.

    `pelo` es lo que se le parece alrededor de la cabeza, y puede traer fondo. Por eso no se
    acepta suelto: decide cada pieza del dibujo entera, según cuánto de ella parece figura.
    """
    alto, ancho = figura.shape
    chica = _reducir(rgb, LADO_CONTORNO)
    medida = chica.shape[1::-1]
    a *= medida[0] / ancho
    f, p = (cv2.resize(m.astype(np.uint8), medida, interpolation=cv2.INTER_NEAREST) for m in (figura, pelo))

    def nucleo(veces):
        return np.ones((2 * max(1, round(veces * a)) + 1,) * 2, np.uint8)

    # Segunda pasada de GrabCut, solo cerca de la figura y con los colores del pelo incluidos.
    posible = f | p
    marcas = np.where(posible > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    marcas[cv2.dilate(posible, nucleo(0.5)) == 0] = cv2.GC_BGD
    marcas[cv2.erode(f, nucleo(0.08)) > 0] = cv2.GC_FGD
    posible |= _alisar(_grabcut(chica, marcas, 2))

    piezas = _piezas(chica)
    area = np.bincount(piezas.ravel())
    parte = np.bincount(piezas.ravel(), weights=posible.ravel()) / np.maximum(area, 1)
    # Una pieza enorme puede juntar pelo y cielo negro: en esas vale la primera pasada.
    chicas = area < 0.8 * a * a
    chicas[0] = False
    f[(chicas & (parte > 0.6))[piezas]] = 1
    f[(chicas & (parte < 0.5))[piezas]] = 0
    grande = cv2.resize(_sin_manchas(_alisar(f)).astype(np.float32), (ancho, alto), interpolation=cv2.INTER_LINEAR)
    return grande >= 0.5


def familia_de_color(rgb: np.ndarray, muestra: np.ndarray, donde: np.ndarray, dentro=None) -> np.ndarray:
    """Píxeles de `donde` con el color principal de la muestra, con sus luces y sombras.

    Los de `dentro` se aceptan si su tono más parecido es del grupo. Los demás tienen que
    parecerse de verdad.
    """
    elegida = np.zeros(donde.shape, bool)
    if not muestra.any() or not donde.any():
        return elegida
    # Convertir solo los píxeles que se necesitan, incluso en una imagen grande.
    def convertir(mascara):
        lab = cv2.cvtColor(rgb[mascara][None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0]
        lab[:, 0] *= 0.5
        return lab

    puntos = convertir(muestra)
    puntos = puntos[::max(1, len(puntos) // 20000)]
    cajas = dividir_colores(puntos, np.ones(len(puntos)), 6)
    centros = np.array([puntos[i].mean(0) for i in cajas])
    cuantos = np.array([len(i) for i in cajas])
    # Los tonos parecidos se encadenan en familias, y gana la familia que más ocupa.
    vecinos = np.linalg.norm(centros[:, None] - centros[None], axis=2) < PARECIDO_COLOR
    for _ in centros:
        vecinos = (vecinos.astype(int) @ vecinos.astype(int)) > 0
    grupo = vecinos[np.argmax(vecinos @ cuantos)]
    colores = convertir(donde)
    distancias = np.stack([np.sum((colores - c) ** 2, axis=1) for c in centros], 1)
    parecido = distancias.min(1) < PARECIDO_COLOR ** 2
    if dentro is not None:
        parecido |= dentro[donde]
    elegida[donde] = grupo[distancias.argmin(1)] & parecido
    return elegida


def ajustar_al_pelo(rgb: np.ndarray, zona: np.ndarray, figura: np.ndarray, a: float) -> np.ndarray:
    """De una zona pintada a mano alzada deja solo el pelo. `a` es el ancho de la cara.

    La muestra limita los tonos para evitar arrastrar la cara con el pelo.
    """
    if (zona & figura).sum() < 50:
        return zona
    margen = max(2, round(0.03 * a))
    cerca = (cv2.dilate(zona.astype(np.uint8), np.ones((2 * margen + 1,) * 2, np.uint8)) > 0) & figura
    fina = familia_de_color(rgb, zona & figura, cerca, zona).astype(np.uint8)
    lado = 2 * max(1, round(0.01 * a)) + 1
    cruz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lado, lado))
    fina = cv2.morphologyEx(cv2.morphologyEx(fina, cv2.MORPH_CLOSE, cruz), cv2.MORPH_OPEN, cruz)
    # Fuera los trocitos sueltos, como una pestaña o la línea del mentón.
    cantidad, partes, datos, _ = cv2.connectedComponentsWithStats(fina)
    validas = datos[:, cv2.CC_STAT_AREA] >= 0.03 * zona.sum()
    validas[0] = False
    fina = validas[partes]
    return fina if fina.any() else zona


def rellenar_fondo(rgb: np.ndarray, personaje: np.ndarray, margen: int, orilla: int) -> np.ndarray:
    """Reconstruye el fondo detrás del borde del personaje.

    Solo importa una franja de `margen` píxeles: el resto queda siempre tapado.
    """
    # Se agranda la máscara `orilla` píxeles para no copiar el contorno del personaje al fondo.
    tapado = cv2.dilate(personaje, np.ones((2 * orilla + 1,) * 2, np.uint8))
    if tapado.all():
        return rgb.copy()
    # Primero, cada píxel tapado copia el fondo más cercano. Así el inpainting
    # no toma colores del personaje desde el lado de adentro.
    _, etiquetas = cv2.distanceTransformWithLabels(tapado, cv2.DIST_L2, 5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    libres = tapado == 0
    colores = np.zeros((etiquetas.max() + 1, 3), np.uint8)
    colores[etiquetas[libres]] = rgb[libres]
    fondo = colores[etiquetas]
    lado = 2 * margen + 1
    interior = cv2.erode(personaje, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lado, lado)))
    franja = np.where((tapado > 0) & (interior == 0), 255, 0).astype(np.uint8)
    return cv2.inpaint(fondo, franja, 3, cv2.INPAINT_TELEA)


# --- Ayudas que se aprietan a propósito. El resultado se corrige con el pincel ---

def huecos_del_fondo(imagen: np.ndarray) -> np.ndarray | None:
    """Fondo encerrado por la figura, como el que queda entre un brazo y el cuerpo. None si el fondo no es liso.

    Se distingue de una prenda del mismo color en que no tiene ni una sombra: es exactamente el fondo.
    """
    if tiene_transparencia(imagen):
        return np.zeros(imagen.shape[:2], bool)  # ahí los huecos ya vienen transparentes
    rgb = imagen[..., :3]
    figura = _fondo_liso(rgb)
    if figura is None:
        return None
    color = np.median(rgb[figura == 0], 0)
    igual = ((np.abs(rgb.astype(int) - color).max(2) <= 6) & (figura > 0)).astype(np.uint8)
    cantidad, partes, datos, _ = cv2.connectedComponentsWithStats(igual, connectivity=4)
    huecos = np.zeros(figura.shape, bool)
    for i in range(1, cantidad):
        # Un brillo del ojo es chico, y dentro de una prenda blanca siempre hay algún tono.
        if datos[i, cv2.CC_STAT_AREA] >= max(30, figura.size * 0.0004):
            parte = partes == i
            if rgb[parte].std(0).max() < 1.5:
                huecos |= parte
    return huecos


def afinar_borde(imagen: np.ndarray, zona: np.ndarray, a: float) -> np.ndarray:
    """Ajusta el borde de lo ya pintado al dibujo, solo cerca de él. Lo de adentro y lo de afuera se respeta."""
    if not zona.any() or zona.all():
        return zona
    k = max(1.0, max(zona.shape) / LADO_CONTORNO)
    medida = tuple(max(1, round(v / k)) for v in zona.shape[::-1])
    chica = cv2.resize(imagen[..., :3], medida, interpolation=cv2.INTER_AREA)
    z = (cv2.resize(zona, medida, interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8)
    margen = max(2, round(0.08 * a / k))
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margen + 1,) * 2)
    marcas = np.where(z > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    marcas[cv2.erode(z, nucleo) > 0] = cv2.GC_FGD
    marcas[cv2.dilate(z, nucleo) == 0] = cv2.GC_BGD
    fina = _alisar(_grabcut(chica, marcas, 3)).astype(np.float32)
    fina = np.where(cv2.resize(fina, zona.shape[::-1], interpolation=cv2.INTER_LINEAR) >= 0.5, 255, 0).astype(np.uint8)
    # Si el color no alcanza para distinguirlo, vale más lo que pintó la persona.
    return fina if 0.6 < (fina > 0).sum() / (zona > 0).sum() < 1.6 else zona
