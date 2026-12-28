# Instala lo que falte para abrir el programa. Pregunta antes de descargar.
# Las librerías y FFmpeg quedan en esta carpeta; Python se instala para tu usuario.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$entorno = '.venv\Scripts\python.exe'
$urlFFmpeg = 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip'

function Test-Python($ruta) {
    if (-not $ruta -or -not (Test-Path -LiteralPath $ruta)) { return $false }
    # Hace falta la 3.14 de 64 bits, que es con la que se probó el programa.
    & $ruta -c 'import sys; sys.exit(sys.version_info[:2] != (3, 14) or sys.maxsize < 2**32)'
    return $LASTEXITCODE -eq 0
}

function Find-Python {
    # Se busca en el registro porque ejecutar "python" sin tenerlo abre la tienda de Windows.
    $claves = foreach ($raiz in 'HKCU:', 'HKLM:') {
        foreach ($version in '3.14', '3.14-64') { "$raiz\Software\Python\PythonCore\$version\InstallPath" }
    }
    $rutas = @(foreach ($clave in $claves) {
        if (Test-Path $clave) { (Get-ItemProperty $clave).ExecutablePath }
    })
    $rutas += "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe"
    foreach ($ruta in $rutas) { if (Test-Python $ruta) { return $ruta } }
}

function Get-Faltantes {
    if (-not (Test-Python $entorno)) {
        # Sin entorno no se puede preguntar por FFmpeg, así que se deja para después.
        return @('librerias')
    }
    return @(& $entorno -m steamshowcase.requisitos)
}

function Install-Python {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw 'No se encontró winget. Instala Python 3.14 (64 bits) desde https://www.python.org/downloads/ y vuelve a abrir Iniciar.cmd.'
    }
    winget install --exact --id Python.Python.3.14 --source winget --scope user | Out-Host
    $python = Find-Python
    if (-not $python) {
        throw 'Python no quedó instalado. Instala la versión 3.14 (64 bits) desde https://www.python.org/downloads/ y vuelve a abrir Iniciar.cmd.'
    }
    return $python
}

function Install-Librerias($python) {
    # --clear rehace un entorno que haya quedado a medias.
    if (-not (Test-Python $entorno)) {
        & $python -m venv --clear .venv
        if ($LASTEXITCODE) { throw 'No se pudo crear la carpeta .venv.' }
    }
    & $entorno -m pip install --disable-pip-version-check --only-binary ':all:' -r requirements.txt | Out-Host
    if ($LASTEXITCODE) { throw 'No se pudieron instalar las librerías. Revisa tu conexión y vuelve a intentarlo.' }
}

function Install-FFmpeg {
    $zip = Join-Path $env:TEMP "ffmpeg-$PID.zip"
    try {
        curl.exe --fail --location --progress-bar --output $zip $urlFFmpeg
        if ($LASTEXITCODE) { throw 'No se pudo descargar FFmpeg. Revisa tu conexión y vuelve a intentarlo.' }
        # La suma detecta una descarga incompleta o dañada.
        $suma = "$(curl.exe --fail --silent --location "$urlFFmpeg.sha256")".Trim()
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $suma) {
            throw 'La descarga de FFmpeg llegó dañada. Vuelve a intentarlo.'
        }
        New-Item -ItemType Directory -Force bin | Out-Null
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archivo = [IO.Compression.ZipFile]::OpenRead($zip)
        try {
            # Del ZIP solo se usan estos dos programas.
            foreach ($nombre in 'ffmpeg.exe', 'ffprobe.exe') {
                $entrada = $archivo.Entries | Where-Object Name -eq $nombre | Select-Object -First 1
                if (-not $entrada) { throw "El ZIP de FFmpeg no trae $nombre." }
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entrada, "$PSScriptRoot\bin\$nombre", $true)
            }
        } finally { $archivo.Dispose() }
    } finally { Remove-Item -LiteralPath $zip -ErrorAction SilentlyContinue }
}

try {
    $faltan = Get-Faltantes
    if (-not $faltan) { exit 0 }
    $python = if ($faltan -contains 'librerias') { Find-Python }

    Write-Host "`nPara abrir Showcase GIFs Maker falta instalar:`n"
    if ($faltan -contains 'librerias') {
        if (-not $python) { Write-Host '  - Python 3.14, para tu usuario (python.org, mediante winget)' }
        Write-Host '  - Librerías del programa, en esta carpeta (PyPI, unos 150 MB)'
        Write-Host '  - FFmpeg, en esta carpeta si no lo tienes (gyan.dev, unos 120 MB)'
    } else {
        Write-Host '  - FFmpeg, en esta carpeta (gyan.dev, unos 120 MB)'
    }
    Write-Host "`nSolo se hace una vez. Después el programa funciona sin internet.`n"
    if ((Read-Host '¿Descargar e instalar ahora? (S/N)') -notmatch '^\s*s') {
        Write-Host 'No se instaló nada.'
        exit 1
    }

    if ($faltan -contains 'librerias') {
        if (-not $python) { $python = Install-Python }
        Install-Librerias $python
    }
    if ((Get-Faltantes) -contains 'ffmpeg') { Install-FFmpeg }

    $faltan = Get-Faltantes
    if ($faltan) { throw "Todavía falta: $($faltan -join ', ')." }
    Write-Host "`nListo. Abriendo el programa..."
    exit 0
} catch {
    Write-Host "`n$($_.Exception.Message)" -ForegroundColor Yellow
    exit 1
}
