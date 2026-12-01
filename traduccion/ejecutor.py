"""Lógica del notebook ejecutor de Colab (``notebooks/ejecutor_colab.ipynb``).

El notebook solo orquesta; lo no trivial vive aquí para poder probarlo:

- rutas de la carpeta compartida de Drive (artefactos, resultados, registros);
- comprobación de que el repositorio clonado está en el commit fijado;
- huella de los artefactos (MD5 del tokenizador, MD5 y tamaño de la carpeta de
  datos tokenizados) y verificación contra los valores esperados;
- dependencias a instalar en Colab sin reinstalar PyTorch ni el kernel;
- nombre de la GPU y registro de cada ejecución en Drive;
- comandos de búsqueda (``buscar.py``) y de entrenamiento completo y evaluación
  final de los finalistas (``entrenar_final.py``, issues 009, 011 y 012).

No importa PyTorch al cargarse: funciona en una máquina sin GPU.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from .busqueda import escribir_json_atomico, md5_archivo

#: Artefactos de cada par dentro de la carpeta ``artefactos/`` de Drive
#: (los mismos nombres que genera ``notebooks/Proyecto_final_NLP_AB.ipynb``).
ARTEFACTOS_POR_PAR: dict[str, dict[str, str]] = {
    "en-la": {"tokenizador": "tok_la_8000.model", "datos": "datos/en_la"},
    "en-el": {"tokenizador": "tok_el_16000.model", "datos": "datos/en_el"},
}

#: Submuestra fija de 300 000 pares de griego (issue 007). Igual que
#: ``datos.CARPETA_SUBMUESTRA_GRIEGO``; se repite aquí para no importar ``datos``
#: (y con él ``datasets``) antes de instalar las dependencias en Colab.
CARPETA_SUBMUESTRA_GRIEGO = "datos/en_el_300k"

#: Tareas que lanza el notebook.
TAREAS = ("busqueda", "entrenamiento", "evaluacion")

#: Finalistas que se entrenan a convergencia (igual que ``evaluacion.CONFIGURACIONES_PRUEBA``).
MODELOS_FINALISTAS = ("defecto", "aleatoria", "mmas")

#: Campos de la huella de artefactos que se comparan con los esperados.
CAMPOS_ARTEFACTOS = ("md5_tokenizador", "md5_datos", "bytes_datos")

#: Paquetes de ``requirements.txt`` que no se instalan en Colab: PyTorch viene
#: compilado para su CUDA y el kernel/Jupyter son los del propio Colab.
EXCLUIDOS_EN_COLAB = ("torch", "ipykernel", "jupyter")


class ErrorEjecutor(RuntimeError):
    """Condición que obliga a detener el ejecutor antes de lanzar trabajo."""


class CommitNoCoincide(ErrorEjecutor):
    pass


class ArtefactosNoCoinciden(ErrorEjecutor):
    pass


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RutasEjecutor:
    """Estructura de la carpeta compartida de Drive.

    ``<drive>/artefactos/``  tokenizadores y ``datos/`` (solo lectura)
    ``<drive>/resultados/``  JSON de ``buscar.py`` (``<par>/<aptitud>/...``)
    ``<drive>/resultados_piloto/`` lo mismo con un presupuesto de tokens no real
    ``<drive>/ejecuciones/`` un registro JSON por ejecución del notebook
    """

    drive: Path

    @property
    def artefactos(self) -> Path:
        return self.drive / "artefactos"

    @property
    def resultados(self) -> Path:
        return self.drive / "resultados"

    @property
    def resultados_piloto(self) -> Path:
        """Resultados con un presupuesto de tokens no real (piloto, issue 008):
        nunca se mezclan con los de la noche 1."""
        return self.drive / "resultados_piloto"

    @property
    def ejecuciones(self) -> Path:
        return self.drive / "ejecuciones"

    def tokenizador(self, par: str) -> Path:
        return self.artefactos / _artefactos_de(par)["tokenizador"]

    def datos(self, par: str) -> Path:
        return self.artefactos / _artefactos_de(par)["datos"]

    def datos_entrenamiento(self, par: str) -> Path:
        """Datos con los que se entrenan los finalistas (issues 011 y 012).

        En latín, los mismos de la búsqueda. En griego, la submuestra fija de 300 000
        pares del issue 007 (``validation`` y ``test`` son las completas).
        """
        if par == "en-el":
            return self.artefactos / CARPETA_SUBMUESTRA_GRIEGO
        return self.datos(par)

    def crear(self) -> None:
        """Crea las carpetas de resultados (reales y piloto) y registros (no las de artefactos)."""
        self.resultados.mkdir(parents=True, exist_ok=True)
        self.resultados_piloto.mkdir(parents=True, exist_ok=True)
        self.ejecuciones.mkdir(parents=True, exist_ok=True)


def _artefactos_de(par: str) -> dict[str, str]:
    try:
        return ARTEFACTOS_POR_PAR[par]
    except KeyError:
        raise ValueError(f"Par de idiomas desconocido: {par!r}. Opciones: {tuple(ARTEFACTOS_POR_PAR)}") from None


# ---------------------------------------------------------------------------
# Commit
# ---------------------------------------------------------------------------


def _git(carpeta: str | Path, *argumentos: str) -> str:
    return subprocess.run(
        ["git", *argumentos], cwd=carpeta, capture_output=True, text=True, check=True, timeout=60
    ).stdout.strip()


def comprobar_commit(carpeta_repo: str | Path, commit_esperado: str) -> str:
    """Comprueba que el repositorio está en ``commit_esperado`` y sin cambios.

    Acepta el hash abreviado (al menos 7 caracteres). Devuelve el hash completo
    o lanza ``CommitNoCoincide``.
    """
    esperado = (commit_esperado or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{7,40}", esperado):
        raise CommitNoCoincide(
            f"Commit fijado inválido: {commit_esperado!r}. Usa un hash de git (7 a 40 caracteres hexadecimales)."
        )
    try:
        actual = _git(carpeta_repo, "rev-parse", "HEAD")
        cambios = _git(carpeta_repo, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError) as error:
        raise CommitNoCoincide(f"No se pudo leer el commit de {carpeta_repo}: {error}") from error
    if not actual.startswith(esperado):
        raise CommitNoCoincide(f"El repositorio está en {actual[:12]}, pero el commit fijado es {esperado}.")
    if cambios:
        raise CommitNoCoincide(f"El repositorio tiene cambios sin confirmar:\n{cambios}")
    return actual


# ---------------------------------------------------------------------------
# Huella de los artefactos
# ---------------------------------------------------------------------------


def _archivos_de(carpeta: Path) -> list[Path]:
    return sorted(
        (p for p in carpeta.rglob("*") if p.is_file()), key=lambda p: p.relative_to(carpeta).as_posix()
    )


def md5_carpeta(carpeta: str | Path) -> str:
    """MD5 de una carpeta: ruta relativa y MD5 de cada archivo, en orden.

    No depende del sistema operativo ni del orden en que se copiaron los archivos,
    así que Windows (dueño de la GPU) y Colab (Linux) obtienen el mismo valor.
    """
    carpeta = Path(carpeta)
    resumen = hashlib.md5()
    for archivo in _archivos_de(carpeta):
        resumen.update(f"{archivo.relative_to(carpeta).as_posix()}\0{md5_archivo(archivo)}\n".encode())
    return resumen.hexdigest()


def bytes_carpeta(carpeta: str | Path) -> int:
    """Tamaño total en bytes de los archivos de una carpeta."""
    return sum(p.stat().st_size for p in _archivos_de(Path(carpeta)))


def huella_artefactos(rutas: RutasEjecutor, par: str, datos: str | Path | None = None) -> dict[str, Any]:
    """MD5 del tokenizador, MD5 y bytes de la carpeta de datos de un par.

    ``datos`` sustituye a la carpeta de datos de la búsqueda (p. ej., la submuestra
    griega de ``RutasEjecutor.datos_entrenamiento``). Lanza ``ArtefactosNoCoinciden``
    si falta alguno de los dos artefactos.
    """
    tokenizador = rutas.tokenizador(par)
    datos = Path(datos) if datos is not None else rutas.datos(par)
    faltan = [str(r) for r, existe in ((tokenizador, tokenizador.is_file()), (datos, datos.is_dir())) if not existe]
    if faltan:
        raise ArtefactosNoCoinciden("Faltan artefactos en Drive:\n  " + "\n  ".join(faltan))
    return {
        "par": par,
        "md5_tokenizador": md5_archivo(tokenizador),
        "md5_datos": md5_carpeta(datos),
        "bytes_datos": bytes_carpeta(datos),
    }


def diferencias_artefactos(obtenida: dict[str, Any], esperada: dict[str, Any]) -> list[str]:
    """Campos de ``CAMPOS_ARTEFACTOS`` que no coinciden (o no están anotados)."""
    diferencias = []
    for campo in CAMPOS_ARTEFACTOS:
        valor_esperado = esperada.get(campo)
        if valor_esperado is None:
            diferencias.append(f"{campo}: sin anotar (obtenido {obtenida.get(campo)!r})")
        elif obtenida.get(campo) != valor_esperado:
            diferencias.append(f"{campo}: esperado {valor_esperado!r}, obtenido {obtenida.get(campo)!r}")
    return diferencias


def verificar_artefactos(
    rutas: RutasEjecutor, par: str, esperada: dict[str, Any], datos: str | Path | None = None
) -> dict[str, Any]:
    """Calcula la huella de los artefactos y se detiene si no es la esperada.

    ``esperada`` son los valores anotados en ``issues/001-regenerar-artefactos-y-entorno.md``.
    Un valor sin anotar (``None``) también detiene la ejecución: nunca se entrena
    con artefactos que nadie ha validado.
    """
    obtenida = huella_artefactos(rutas, par, datos)
    diferencias = diferencias_artefactos(obtenida, esperada)
    if diferencias:
        raise ArtefactosNoCoinciden(
            f"La huella de los artefactos de {par} no coincide con la anotada (issues 001 y 007):\n  "
            + "\n  ".join(diferencias)
        )
    return obtenida


def crear_artefactos_simulados(rutas: RutasEjecutor, par: str) -> None:
    """Crea artefactos falsos (contenido fijo) para probar el ejecutor sin Drive."""
    tokenizador, datos = rutas.tokenizador(par), rutas.datos(par)
    tokenizador.parent.mkdir(parents=True, exist_ok=True)
    tokenizador.write_bytes(f"tokenizador simulado {par}\n".encode())
    for particion in ("train", "validation", "test"):
        (datos / particion).mkdir(parents=True, exist_ok=True)
        (datos / particion / "data-00000-of-00001.arrow").write_bytes(f"{par} {particion}\n".encode() * 10)


# ---------------------------------------------------------------------------
# Dependencias y entorno
# ---------------------------------------------------------------------------


def _nombre_paquete(linea: str) -> str:
    return re.split(r"[=<>!~\[;\s]", linea, maxsplit=1)[0].strip().lower()


def dependencias_para_colab(
    texto_requirements: str, excluidos: tuple[str, ...] = EXCLUIDOS_EN_COLAB
) -> list[str]:
    """Líneas de ``requirements.txt`` a instalar en Colab (sin comentarios ni excluidos)."""
    lineas = []
    for linea in texto_requirements.splitlines():
        linea = linea.split("#", 1)[0].strip()
        if linea and _nombre_paquete(linea) not in excluidos:
            lineas.append(linea)
    return lineas


def version_fijada(texto_requirements: str, paquete: str) -> str | None:
    """Versión fijada con ``==`` para ``paquete`` en ``requirements.txt`` (o ``None``)."""
    for linea in texto_requirements.splitlines():
        linea = linea.split("#", 1)[0].strip()
        if _nombre_paquete(linea) == paquete.lower() and "==" in linea:
            return linea.split("==", 1)[1].strip()
    return None


def aviso_version_torch(texto_requirements: str, instalada: str | None) -> str | None:
    """Aviso si el PyTorch instalado difiere del fijado (``+cu…`` se ignora)."""
    fijada = version_fijada(texto_requirements, "torch")
    if fijada is None:
        return None
    if instalada is None:
        return f"PyTorch no está instalado (fijado: {fijada})."
    if instalada.split("+", 1)[0] != fijada:
        return (
            f"PyTorch instalado {instalada} ≠ fijado {fijada}. Se usa el de Colab; "
            "la versión real queda registrada en la huella de cada resultado."
        )
    return None


def version_instalada(paquete: str) -> str | None:
    try:
        return metadata.version(paquete)
    except metadata.PackageNotFoundError:
        return None


def nombre_gpu() -> str | None:
    """Nombre de la GPU (vía PyTorch o ``nvidia-smi``), o ``None`` si no hay."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        salida = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
        return salida.splitlines()[0] if salida else None
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------
# Lanzamiento y registro
# ---------------------------------------------------------------------------


def comando_busqueda(
    carpeta_repo: str | Path,
    rutas: RutasEjecutor,
    metodo: str,
    semilla: int,
    par: str,
    aptitud: str,
    fragmento: int = 1,
    fragmentos: int = 1,
    python: str = sys.executable,
    presupuesto_tokens: str = "real",
    presupuesto: int | None = None,
) -> list[str]:
    """Comando de ``buscar.py`` que escribe directamente en la carpeta de Drive.

    La caché JSON se reescribe tras cada evaluación, así que relanzar el mismo
    comando tras un corte de Colab continúa sin repetir evaluaciones.

    Con la aptitud real y ``presupuesto_tokens`` distinto de ``"real"`` (p. ej.
    ``"minimo"`` en el piloto) se escribe en ``resultados_piloto/``. ``presupuesto``
    limita las evaluaciones de la búsqueda aleatoria (por defecto, las de ``buscar.py``).
    """
    presupuesto_tokens = str(presupuesto_tokens).strip().lower()
    es_piloto = aptitud == "real" and presupuesto_tokens != "real"
    comando = [
        python,
        str(Path(carpeta_repo) / "buscar.py"),
        "--metodo", metodo,
        "--semilla", str(semilla),
        "--par", par,
        "--aptitud", aptitud,
        "--salida", str(rutas.resultados_piloto if es_piloto else rutas.resultados),
    ]  # fmt: skip
    if aptitud == "real":
        # La aptitud real lee el tokenizador y los datos de ``artefactos/`` en Drive.
        comando += ["--artefactos", str(rutas.artefactos), "--presupuesto-tokens", presupuesto_tokens]
    if presupuesto is not None:
        comando += ["--presupuesto", str(presupuesto)]
    if metodo == "aleatoria":
        comando += ["--fragmento", str(fragmento), "--fragmentos", str(fragmentos)]
    return comando


def clave_huella(par: str, tarea: str) -> str:
    """Clave de ``HUELLA_ESPERADA`` que corresponde a ``tarea``.

    El entrenamiento y la evaluación en griego usan la submuestra de 300k
    (``"en-el-300k"``, valores del issue 007); el resto, la del par (issue 001).
    """
    if tarea not in TAREAS:
        raise ValueError(f"Tarea desconocida: {tarea!r}. Opciones: {TAREAS}")
    return "en-el-300k" if par == "en-el" and tarea != "busqueda" else par


def carpeta_datos_tarea(rutas: RutasEjecutor, par: str, tarea: str) -> Path:
    """Carpeta de datos que usa ``tarea`` (y cuya huella se verifica)."""
    return rutas.datos(par) if tarea == "busqueda" else rutas.datos_entrenamiento(par)


def es_piloto_entrenamiento(max_epocas: int | None, n_validacion: int | None) -> bool:
    """Un entrenamiento recortado (prueba de humo) nunca escribe en ``resultados/``."""
    return max_epocas is not None or n_validacion is not None


def salida_entrenamiento(rutas: RutasEjecutor, piloto: bool) -> Path:
    return rutas.resultados_piloto if piloto else rutas.resultados


def ruta_configuracion_finalista(rutas: RutasEjecutor, modelo: str, semilla: int = 0) -> Path | None:
    """JSON de la búsqueda de latín de la que sale la configuración de ``modelo``.

    ``defecto`` no necesita ninguno. ``mmas`` sale de la caché de MMAS y
    ``aleatoria`` de la búsqueda aleatoria ya fusionada, ambas de la noche 1 de
    latín (issue 010). En griego se usan las mismas: la configuración se transfiere
    desde latín (issue 012).
    """
    if modelo not in MODELOS_FINALISTAS:
        raise ValueError(f"Modelo desconocido: {modelo!r}. Opciones: {MODELOS_FINALISTAS}")
    base = rutas.resultados / "en-la" / "real"
    if modelo == "mmas":
        return base / "cache_aptitud.json"
    if modelo == "aleatoria":
        return base / f"aleatoria_semilla{semilla}.json"
    return None


def comando_entrenamiento(
    carpeta_repo: str | Path,
    rutas: RutasEjecutor,
    par: str,
    modelo: str,
    semilla: int = 0,
    max_epocas: int | None = None,
    n_validacion: int | None = None,
    python: str = sys.executable,
) -> list[str]:
    """Comando de ``entrenar_final.py entrenar`` con artefactos y salida en Drive.

    El mejor modelo queda en ``<salida>/modelos/<par>/<modelo>/``, con ``<salida>``
    igual a ``resultados/`` o, si se recorta (``max_epocas`` o ``n_validacion``),
    ``resultados_piloto/``. Se detiene antes de lanzar nada si falta el JSON de la
    búsqueda del que sale la configuración.
    """
    desde = ruta_configuracion_finalista(rutas, modelo, semilla)
    if desde is not None and not desde.is_file():
        raise ErrorEjecutor(
            f"No existe {desde}: la configuración de {modelo!r} sale de la búsqueda de latín de la noche 1 "
            "(issue 010). Para 'aleatoria', fusiona antes los 3 fragmentos con fusionar.py."
        )
    piloto = es_piloto_entrenamiento(max_epocas, n_validacion)
    comando = [
        python,
        str(Path(carpeta_repo) / "entrenar_final.py"),
        "entrenar",
        "--par", par,
        "--nombre", modelo,
        "--semilla", str(semilla),
        "--artefactos", str(rutas.artefactos),
        "--datos", str(rutas.datos_entrenamiento(par)),
        "--salida", str(salida_entrenamiento(rutas, piloto)),
    ]  # fmt: skip
    if desde is not None:
        comando += ["--desde", str(desde)]
    if max_epocas is not None:
        comando += ["--max-epocas", str(max_epocas)]
    if n_validacion is not None:
        comando += ["--n-validacion", str(n_validacion)]
    return comando


def comando_evaluacion(
    carpeta_repo: str | Path,
    rutas: RutasEjecutor,
    par: str,
    piloto: bool = False,
    incluir_ter: bool = False,
    python: str = sys.executable,
) -> list[str]:
    """Comando de ``entrenar_final.py evaluar``: evalúa en prueba los finalistas ya entrenados del par."""
    comando = [
        python,
        str(Path(carpeta_repo) / "entrenar_final.py"),
        "evaluar",
        "--par", par,
        "--artefactos", str(rutas.artefactos),
        "--datos", str(rutas.datos_entrenamiento(par)),
        "--salida", str(salida_entrenamiento(rutas, piloto)),
    ]  # fmt: skip
    if incluir_ter:
        comando.append("--ter")
    return comando


def entrenamiento_terminado(rutas: RutasEjecutor, par: str, modelo: str, piloto: bool = False) -> dict[str, Any] | None:
    """Resumen de un entrenamiento ya terminado de ``modelo``, o ``None``.

    Sirve para no repetir un entrenamiento de ≈40 min si se vuelve a ejecutar todo
    el notebook. Un entrenamiento cortado a mitad (sin ``motivo_parada``) cuenta
    como no terminado: al relanzarlo, ``entrenar_final.py`` lo retoma desde la
    última época completa.
    """
    import json

    carpeta = salida_entrenamiento(rutas, piloto) / "modelos" / par / modelo
    historial, metadatos = carpeta / "entrenamiento.json", carpeta / "metadatos.json"
    if not (historial.is_file() and metadatos.is_file()):
        return None
    try:
        resumen = json.loads(historial.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return resumen if resumen.get("motivo_parada") else None


def ejecutar_con_salida(comando: list[str], carpeta: str | Path) -> int:
    """Ejecuta ``comando`` mostrando su salida línea a línea (también en Colab).

    Devuelve el código de salida del proceso.
    """
    entorno = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with subprocess.Popen(
        comando,
        cwd=carpeta,
        env=entorno,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as proceso:
        assert proceso.stdout is not None
        for linea in proceso.stdout:
            print(linea, end="", flush=True)
    return proceso.returncode


def registrar_ejecucion(rutas: RutasEjecutor, datos: dict[str, Any]) -> Path:
    """Guarda en ``<drive>/ejecuciones/`` un JSON con lo que se ejecutó y dónde."""
    marca = time.strftime("%Y%m%d-%H%M%S")
    partes = [marca, str(datos.get("tarea", "tarea")), str(datos.get("metodo", "")), str(datos.get("par", ""))]
    nombre = "_".join(p for p in partes if p)
    ruta = rutas.ejecuciones / f"{nombre}.json"
    escribir_json_atomico(ruta, {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), **datos})
    return ruta
