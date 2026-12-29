# Showcase GIFs Maker

Anima una ilustración para que respire y parpadee, y la prepara para los expositores de tu perfil de Steam.

## Instalar y abrir

Necesitas Windows 10 u 11 de 64 bits, alrededor de 1 GB libre e internet la primera vez.

1. En la página del proyecto en GitHub, pulsa **Code → Download ZIP**.
2. Haz clic derecho en el ZIP y elige **Extraer todo**. No lo abras desde dentro del ZIP.
3. En la carpeta extraída, abre **Iniciar.cmd** con doble clic.
4. La primera vez te muestra qué falta y pregunta si quieres instalarlo. Escribe **S** y pulsa Enter. Puede tardar varios minutos según tu conexión; al terminar, el programa se abre solo.

Las siguientes veces, **Iniciar.cmd** abre el programa directamente, sin descargar nada.

Se instala solo lo que no tengas:

| Qué | De dónde | Dónde queda |
| --- | --- | --- |
| Python 3.14 | python.org, mediante winget | En tu usuario de Windows |
| PySide6, OpenCV, NumPy y pytest | PyPI | `.venv/`, en esta carpeta |
| FFmpeg | [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) | `bin/`, en esta carpeta |

Para desinstalarlo, borra la carpeta, guardando antes lo que quieras conservar de `salida/` y `zonas/`. Python se quita aparte, desde la configuración de Windows.

### Si algo falla

- **Windows avisa que protegió tu PC:** aparece con archivos descargados que no tienen firma digital, y este no la tiene. Puedes leer `Iniciar.cmd` e `instalar.ps1` con el Bloc de notas antes de decidir si lo ejecutas.
- **Se cortó la descarga:** abre **Iniciar.cmd** otra vez; continúa con lo que falte.
- **No se encontró winget:** instala Python 3.14 de 64 bits desde [python.org](https://www.python.org/downloads/) y vuelve a abrir **Iniciar.cmd**.
- **Prefieres hacerlo a mano:** instala Python 3.14, coloca `ffmpeg.exe` y `ffprobe.exe` en `bin/` o en el PATH, y ejecuta en PowerShell, dentro de esta carpeta:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Animar tu propia imagen

1. En **Respiración**, pulsa **Abrir imagen** y elige un PNG o JPG.
2. Traza tres líneas a pulso sobre la cara, arrastrando el mouse: una justo por encima de los ojos, otra justo por debajo y la última de la frente al mentón. Con ellas el programa ubica la cara y los ojos, separa al personaje del fondo y decide qué se mueve. No hace falta ser preciso: puedes arrastrar las puntas para corregirlas, o pulsar otra vez **Marcar la cara** para repetirlas. Si hay varios personajes, traza las líneas en el que se va a mover. Si un ojo está tapado por el pelo, bórralo en **Parpadeo → Borrar ojo**.
3. Revisa la selección del personaje. Con el pincel o el polígono puedes agregar lo que falte o quitar lo que sobre: lo que agregues también se mueve. **Seleccionar de nuevo** repite la búsqueda sin tus retoques. **Quitar huecos** deja fuera el fondo que queda entre un brazo y el cuerpo, si es de un solo color, y **Ajustar borde** acerca la selección al dibujo. Puedes deshacer con **Ctrl+Z**.
4. En **General**, elige un preajuste: **Sutil**, **Normal**, **Marcado** o **Natural**. Con los controles de abajo subes o bajas la respiración, la cabeza y el pelo. Con **Guardar** y **Abrir** reutilizas tus ajustes en otras imágenes.
5. Para el parpadeo, abre **Parpadeo**, pulsa **Color de piel** y haz clic en la piel que quieres copiar; sirve para los dos ojos, y puedes elegir otro color en cada uno. Si la piel tiene sombra o luz de un lado, pulsa **Sumar tono** y haz clic en uno a tres lugares más alrededor del ojo: el párpado pasa de un color a otro. **Línea** cambia el grosor del ojo cerrado. Con **Marcar ojo** se ven los puntos de cada párpado y se arrastran para corregirlos. Si un ojo quedó mal marcado, pulsa **Borrar ojo** y márcalo con cuatro clics: una esquina, la otra, la pestaña de arriba y el borde de abajo.
6. Pulsa **Ver animación** y después **Enviar a Dividir y exportar**. Para un solo GIF, elige **Ilustración destacada** y pulsa **Exportar** o **Ajustar al límite**. Si sigues editando, no hace falta enviarla de nuevo: al exportar se usa lo último que cambiaste. La vista previa de **Dividir** sí muestra lo que enviaste.

**Ajustar al límite** busca la mejor calidad que entre en el peso de Steam. Si para eso hay que bajarla de forma visible, muestra las opciones lado a lado para que elijas una, o ninguna. Por ejemplo, omitir los cambios de color muy leves puede conservar los 256 colores.

El **proyecto** guarda los ajustes, las zonas y la referencia a tu imagen. El **preajuste** guarda el movimiento para reutilizarlo con otros dibujos. También encontrarás una copia en [preajustes/Natural.json](preajustes/Natural.json).

## Archivos y funcionamiento local

- `salida/exportaciones/` agrupa las piezas por expositor. Si eliges otra carpeta, se respeta esa ubicación.
- `zonas/` se crea al guardar correcciones para una imagen.
- Una vez instalado, el programa funciona sin internet ni cuentas. Usa reglas de color y contornos propias, sin modelos ni detectores de terceros. Las marcas que propone son aproximadas, especialmente con fondos complejos.

Para exportar un proyecto guardado directamente desde PowerShell, ejecuta

```powershell
.\.venv\Scripts\python.exe -m steamshowcase export proyectos\mi_proyecto.json --out salida\exportaciones --ajustar
```

## Licencia

Copyright (C) 2026 SokomiSK

Este programa es software libre: puedes usarlo, modificarlo y compartirlo según la [GNU Affero General Public License, versión 3](LICENSE). Si distribuyes una copia o una versión modificada, tienes que entregar también su código con la misma licencia. Se ofrece sin ninguna garantía.

Este es un proyecto independiente, sin relación con Valve ni respaldo suyo. Steam es una marca de Valve Corporation. Usa solo imágenes que tengas derecho a publicar.
