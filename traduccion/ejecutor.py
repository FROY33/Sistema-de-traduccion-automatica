"""Lógica del notebook ejecutor de Colab (``notebooks/ejecutor_colab.ipynb``).

El notebook solo orquesta; lo no trivial vive aquí para poder probarlo:

- rutas de la carpeta compartida de Drive (artefactos, resultados, registros);
- comprobación de que el repositorio clonado está en el commit fijado;
- huella de los artefactos (MD5 del tokenizador, MD5 y tamaño de la carpeta de
  datos tokenizados) y verificación contra los valores esperados;
- dependencias a instalar en Colab sin reinstalar PyTorch ni el kernel;
- nombre de la GPU y registro de cada ejecución en Drive;
- comandos de búsqueda (``buscar.py``) y de entrenamiento completo y evaluación
  final de los finalistas (``entrenar_final.py``, issues 009, 011 y 012);
- prueba de corte automática (``PRUEBA_CORTE`` en el notebook): corta la sesión en
  el momento justo y, al relanzar, verifica que la búsqueda o el entrenamiento se
  reanudaron sin repetir ni perder trabajo.

No importa PyTorch al cargarse: funciona en una máquina sin GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from .busqueda import (
    PRESUPUESTO_POR_DEFECTO,
    VARIABLE_RETARDO_FALSA,
    escribir_json_atomico,
    evaluaciones_del_fragmento,
    md5_archivo,
    ruta_resultados,
)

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

#: Tope de parámetros para entrenar finalistas en griego (issue 012). El de la
#: búsqueda (40 M, ``modelo.TOPE_PARAMETROS``) limita qué configuraciones prueba
#: MMAS en latín; en griego el vocabulario de 16 000 piezas (frente a 8 000) agranda
#: los embeddings y la mejor de MMAS transferida sin cambios pasa a ≈41.8 M. Cabe
#: de sobra en la T4 (15 GB); se sube el tope solo para no alterar la configuración.
TOPE_PARAMETROS_GRIEGO = 45_000_000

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
    if par == "en-el":
        comando += ["--tope-parametros", str(TOPE_PARAMETROS_GRIEGO)]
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


# ---------------------------------------------------------------------------
# Prueba de corte automática (``PRUEBA_CORTE`` en el notebook)
# ---------------------------------------------------------------------------
#
# Primera ejecución: se vigila el subproceso y, en cuanto hay ``n`` evaluaciones
# nuevas guardadas (búsqueda) o la época ``n`` está completa y la siguiente ya
# empezó (entrenamiento), se mata el subproceso, se anota en Drive un marcador
# ``ejecuciones/corte_pendiente_<clave>.json`` con lo que quedó guardado y se
# corta la sesión (en Colab, *Desconectar y borrar entorno de ejecución*).
#
# Segunda ejecución (mismo notebook, misma configuración): como existe el
# marcador, no se corta; se ejecuta normalmente capturando la salida, se
# comprueba que la reanudación hizo exactamente lo que faltaba, se emite el
# veredicto y se borra el marcador.

#: Veredictos que imprime la verificación tras relanzar.
PRUEBA_SUPERADA = "PRUEBA DE CORTE SUPERADA"
PRUEBA_FALLIDA = "PRUEBA DE CORTE FALLIDA"

#: Línea de ``buscar.py`` con las evaluaciones hechas en esta ejecución
#: (aleatoria: «... | nuevas en esta ejecución: K»; MMAS: «Evaluaciones nuevas en
#: esta ejecución: K (el resto ...)»).
_PATRON_NUEVAS = re.compile(r"nuevas en esta ejecución: (\d+)", re.IGNORECASE)
#: Línea de ``entrenar_final.py`` al reanudar: «Reanudando desde la época N/M ...».
_PATRON_REANUDACION = re.compile(r"Reanudando desde la época (\d+)/")
#: Línea de progreso que ``entrenamiento_completo`` imprime justo después de
#: guardar el estado de la época: «época N/M | pérdida ...».
_PATRON_EPOCA = re.compile(r"^\s*época (\d+)/\d+ \|", re.MULTILINE)


class PruebaCorteFallida(ErrorEjecutor):
    """La reanudación tras el corte no hizo lo esperado."""


class CorteSimulado(ErrorEjecutor):
    """Modo local: se mató el subproceso para simular el corte; hay que relanzar."""


@dataclass(frozen=True)
class ObjetivoCorte:
    """Qué se vigila en una prueba de corte y cómo se identifica.

    ``archivo`` es el JSON de resultados de la búsqueda (formato de ``CacheJSON``)
    o la carpeta del modelo del entrenamiento. ``total_esperado`` (solo búsqueda
    aleatoria) es el número de evaluaciones del fragmento.
    """

    tarea: str
    clave: str
    archivo: Path
    n: int
    total_esperado: int | None = None
    datos: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResultadoEjecucion:
    codigo: int
    salida: str
    cortado: bool = False


@dataclass
class ResultadoPruebaCorte:
    """``fase`` es ``"corte"`` (primera ejecución) o ``"verificacion"`` (al relanzar)."""

    fase: str
    codigo: int
    salida: str
    marcador: dict[str, Any]
    problemas: list[str] = field(default_factory=list)

    @property
    def superada(self) -> bool:
        return self.fase == "verificacion" and not self.problemas

    @property
    def veredicto(self) -> str:
        if self.fase == "corte":
            return "corte realizado: relanza el notebook (Ejecutar todo) para verificar la reanudación"
        if self.problemas:
            return f"{PRUEBA_FALLIDA}: " + "; ".join(self.problemas)
        return PRUEBA_SUPERADA

    def a_registro(self) -> dict[str, Any]:
        return {"fase": self.fase, "veredicto": self.veredicto, "problemas": self.problemas, "marcador": self.marcador}


def _validar_n_corte(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ErrorEjecutor(f"PRUEBA_CORTE debe ser None o un entero ≥ 1 (es {n!r}).")
    return n


def objetivo_corte_busqueda(
    rutas: RutasEjecutor,
    metodo: str,
    semilla: int,
    par: str,
    aptitud: str,
    n: int,
    fragmento: int = 1,
    fragmentos: int = 1,
    presupuesto_tokens: str = "real",
    presupuesto: int | None = None,
) -> ObjetivoCorte:
    """Objetivo de la prueba de corte de ``buscar.py`` (el mismo JSON en el que escribe ``comando_busqueda``)."""
    n = _validar_n_corte(n)
    if metodo == "defecto":
        raise ErrorEjecutor("La prueba de corte no aplica a METODO = 'defecto' (es una sola evaluación).")
    presupuesto_tokens = str(presupuesto_tokens).strip().lower()
    es_piloto = aptitud == "real" and presupuesto_tokens != "real"
    salida = rutas.resultados_piloto if es_piloto else rutas.resultados
    if metodo != "aleatoria":
        fragmento, fragmentos = 1, 1
    archivo = ruta_resultados(salida, par, aptitud, metodo, semilla, fragmento, fragmentos)
    total = None
    if metodo == "aleatoria":
        total = len(evaluaciones_del_fragmento(presupuesto or PRESUPUESTO_POR_DEFECTO, fragmento, fragmentos))
        if n >= total:
            raise ErrorEjecutor(
                f"PRUEBA_CORTE = {n} no deja evaluaciones por hacer: el fragmento tiene {total}. Usa un valor menor."
            )
    sufijo = f"_fragmento{fragmento}de{fragmentos}" if fragmentos > 1 else ""
    return ObjetivoCorte(
        tarea="busqueda",
        clave=f"busqueda_{par}_{aptitud}_{metodo}_semilla{semilla}{sufijo}",
        archivo=archivo,
        n=n,
        total_esperado=total,
        datos={
            "metodo": metodo, "par": par, "semilla": semilla, "aptitud": aptitud,
            "fragmento": fragmento, "fragmentos": fragmentos,
            "presupuesto_tokens": presupuesto_tokens, "presupuesto": presupuesto, "piloto": es_piloto,
        },
    )  # fmt: skip


def objetivo_corte_entrenamiento(
    rutas: RutasEjecutor,
    par: str,
    modelo: str,
    semilla: int,
    n: int,
    max_epocas: int | None = None,
    n_validacion: int | None = None,
) -> ObjetivoCorte:
    """Objetivo de la prueba de corte de ``entrenar_final.py entrenar`` (corta durante la época ``n + 1``)."""
    n = _validar_n_corte(n)
    if max_epocas is not None and n >= max_epocas:
        raise ErrorEjecutor(
            f"PRUEBA_CORTE = {n} debe ser menor que MAX_EPOCAS = {max_epocas}: tras la época del corte "
            "tiene que quedar al menos otra."
        )
    piloto = es_piloto_entrenamiento(max_epocas, n_validacion)
    return ObjetivoCorte(
        tarea="entrenamiento",
        clave=f"entrenamiento_{par}_{modelo}_semilla{semilla}{'_piloto' if piloto else ''}",
        archivo=salida_entrenamiento(rutas, piloto) / "modelos" / par / modelo,
        n=n,
        datos={
            "modelo": modelo, "par": par, "semilla": semilla,
            "max_epocas": max_epocas, "n_validacion": n_validacion, "piloto": piloto,
        },
    )  # fmt: skip


def ruta_marcador_corte(rutas: RutasEjecutor, clave: str) -> Path:
    return rutas.ejecuciones / f"corte_pendiente_{clave}.json"


def leer_marcador_corte(ruta: str | Path) -> dict[str, Any] | None:
    ruta = Path(ruta)
    if not ruta.is_file():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))


def escribir_marcador_corte(ruta: str | Path, datos: dict[str, Any]) -> None:
    escribir_json_atomico(Path(ruta), datos)


def borrar_marcador_corte(ruta: str | Path) -> None:
    Path(ruta).unlink(missing_ok=True)


def contar_evaluaciones(ruta: str | Path) -> int:
    """Evaluaciones guardadas en un JSON con el formato de ``CacheJSON`` (0 si no existe)."""
    ruta = Path(ruta)
    if not ruta.is_file():
        return 0
    return len(json.loads(ruta.read_text(encoding="utf-8")).get("resultados", {}))


def ruta_estado_reanudacion(carpeta_modelo: str | Path) -> Path:
    """``<carpeta del modelo>.reanudacion/estado.pt``, como en ``entrenamiento_completo`` (sin importar torch)."""
    carpeta = Path(carpeta_modelo)
    return carpeta.with_name(carpeta.name + ".reanudacion") / "estado.pt"


def leer_historial_entrenamiento(carpeta_modelo: str | Path) -> dict[str, Any] | None:
    """``entrenamiento.json`` del modelo (historial por época), o ``None``."""
    ruta = Path(carpeta_modelo) / "entrenamiento.json"
    if not ruta.is_file():
        return None
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except ValueError:
        return None


def nuevas_en_ejecucion(salida: str) -> int | None:
    """Evaluaciones nuevas que ``buscar.py`` dice haber hecho en esta ejecución (``None`` si no lo dice)."""
    coincidencias = _PATRON_NUEVAS.findall(salida)
    return int(coincidencias[-1]) if coincidencias else None


def epoca_reanudada(salida: str) -> int | None:
    """Época desde la que ``entrenar_final.py`` dice reanudar (``None`` si no reanudó)."""
    coincidencia = _PATRON_REANUDACION.search(salida)
    return int(coincidencia.group(1)) if coincidencia else None


def ultima_epoca_completa(salida: str) -> int:
    """Última época cuyo estado ya se guardó, según la salida del entrenamiento (0 si ninguna)."""
    return max((int(e) for e in _PATRON_EPOCA.findall(salida)), default=0)


def condicion_corte(objetivo: ObjetivoCorte, guardadas_al_inicio: int = 0) -> Callable[[str], bool]:
    """Función ``salida_hasta_ahora -> bool`` que dice cuándo cortar.

    - Búsqueda: el JSON de Drive tiene al menos ``n`` evaluaciones más que al
      empezar esta ejecución (la caché de MMAS es común a todas las semillas del par).
    - Entrenamiento: la salida ya anunció la época ``n`` (se imprime justo después
      de guardar su estado) y el estado de reanudación existe; la época ``n + 1``
      empieza inmediatamente después.
    """
    if objetivo.tarea == "busqueda":

        def hay_suficientes(_salida: str) -> bool:
            try:
                return contar_evaluaciones(objetivo.archivo) - guardadas_al_inicio >= objetivo.n
            except (OSError, ValueError):  # justo se estaba reemplazando: se mira en el siguiente sondeo
                return False

        return hay_suficientes
    ruta_estado = ruta_estado_reanudacion(objetivo.archivo)
    return lambda salida: ultima_epoca_completa(salida) >= objetivo.n and ruta_estado.is_file()


def ejecutar_vigilado(
    comando: list[str],
    carpeta: str | Path,
    debe_cortar: Callable[[str], bool] | None = None,
    intervalo: float = 2.0,
    mostrar: bool = True,
    entorno: dict[str, str] | None = None,
) -> ResultadoEjecucion:
    """Como ``ejecutar_con_salida``, pero captura la salida y puede matar el proceso.

    ``debe_cortar`` recibe la salida acumulada; se consulta cada vez que llega una
    línea y, como mucho, cada ``intervalo`` segundos. Si devuelve ``True`` con el
    proceso aún vivo, se mata (como haría el corte de Colab) y ``cortado`` vale ``True``.
    ``entorno`` añade variables de entorno al subproceso.
    """
    entorno = {**os.environ, **(entorno or {}), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    lineas: list[str] = []
    # Un hilo lee la salida y la deja en la cola; se imprime desde el hilo principal
    # (en Colab, lo que imprime otro hilo puede no llegar a la celda).
    cola: queue.Queue[str | None] = queue.Queue()
    cortado = False

    def recoger(espera: float | None) -> bool:
        """Imprime y acumula lo que haya en la cola; ``True`` si el proceso cerró su salida."""
        pendientes: list[str | None] = []
        try:
            pendientes.append(cola.get(timeout=espera) if espera else cola.get_nowait())
            while True:
                pendientes.append(cola.get_nowait())
        except queue.Empty:
            pass
        for linea in pendientes:
            if linea is None:
                return True
            lineas.append(linea)
            if mostrar:
                print(linea, end="", flush=True)
        return False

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
        flujo = proceso.stdout

        def leer() -> None:
            for linea in flujo:
                cola.put(linea)
            cola.put(None)

        lector = threading.Thread(target=leer, daemon=True)
        lector.start()
        while not recoger(intervalo):
            if debe_cortar is not None and proceso.poll() is None and debe_cortar("".join(lineas)):
                proceso.kill()
                proceso.wait()
                cortado = True
                break
        lector.join(timeout=30)
        recoger(None)
        codigo = proceso.wait()
    if cortado and codigo == 0:
        cortado = False  # terminó por su cuenta justo antes de matarlo
    return ResultadoEjecucion(codigo=codigo, salida="".join(lineas), cortado=cortado)


def estado_al_corte(objetivo: ObjetivoCorte, salida: str) -> dict[str, Any]:
    """Lo que quedó guardado tras matar el proceso (lo que se anota en el marcador)."""
    if objetivo.tarea == "busqueda":
        return {"guardadas_al_corte": contar_evaluaciones(objetivo.archivo)}
    historial = leer_historial_entrenamiento(objetivo.archivo) or {}
    return {
        "epoca_al_corte": ultima_epoca_completa(salida),
        "epocas_en_historial_al_corte": historial.get("epocas_entrenadas"),
        "estado_guardado": ruta_estado_reanudacion(objetivo.archivo).is_file(),
    }


def verificar_reanudacion_busqueda(
    marcador: dict[str, Any],
    salida: str,
    codigo: int,
    guardadas_al_relanzar: int,
    guardadas_final: int,
    total_esperado: int | None = None,
) -> list[str]:
    """Problemas de la reanudación de una búsqueda (lista vacía: prueba superada).

    Debe hacer exactamente ``total − guardadas_al_corte`` evaluaciones nuevas y
    terminar con el total, sin perder nada de lo que había en Drive al cortar.
    """
    problemas = []
    al_corte = int(marcador["guardadas_al_corte"])
    if codigo != 0:
        problemas.append(f"buscar.py terminó con código {codigo}")
    if guardadas_al_relanzar != al_corte:
        problemas.append(
            f"al relanzar había {guardadas_al_relanzar} evaluaciones en Drive, pero al cortar había {al_corte}"
        )
    nuevas = nuevas_en_ejecucion(salida)
    if nuevas is None:
        problemas.append("la salida no dice cuántas evaluaciones fueron nuevas en esta ejecución")
    else:
        if nuevas < 1:
            problemas.append("el relanzamiento no hizo ninguna evaluación nueva: el corte no llegó a mitad de la búsqueda")
        if nuevas != guardadas_final - al_corte:
            problemas.append(
                f"evaluaciones nuevas al relanzar: {nuevas}; esperadas {guardadas_final} − {al_corte} = "
                f"{guardadas_final - al_corte}"
            )
        if total_esperado is not None and nuevas != total_esperado - al_corte:
            problemas.append(
                f"evaluaciones nuevas al relanzar: {nuevas}; esperadas {total_esperado} − {al_corte} = "
                f"{total_esperado - al_corte}"
            )
    if total_esperado is not None and guardadas_final != total_esperado:
        problemas.append(f"el JSON terminó con {guardadas_final} evaluaciones; esperadas {total_esperado}")
    return problemas


def verificar_reanudacion_entrenamiento(
    marcador: dict[str, Any], salida: str, codigo: int, resumen: dict[str, Any] | None
) -> list[str]:
    """Problemas de la reanudación de un entrenamiento (lista vacía: prueba superada).

    Debe reanudar desde la época del corte, contar al menos una reanudación y
    terminar con un historial continuo (épocas 1..final, sin huecos ni duplicados).
    """
    problemas = []
    epoca = int(marcador["epoca_al_corte"])
    if codigo != 0:
        problemas.append(f"entrenar_final.py terminó con código {codigo}")
    reanudada = epoca_reanudada(salida)
    if reanudada is None:
        problemas.append("la salida no contiene «Reanudando desde la época»: empezó desde cero")
    elif reanudada != epoca:
        problemas.append(f"reanudó desde la época {reanudada}, pero el corte fue tras la época {epoca}")
    if resumen is None:
        problemas.append("no hay entrenamiento.json del modelo")
        return problemas
    if not resumen.get("motivo_parada"):
        problemas.append("el entrenamiento no terminó (sin motivo_parada)")
    if int(resumen.get("reanudaciones") or 0) < 1:
        problemas.append(f"reanudaciones = {resumen.get('reanudaciones')} (se esperaba ≥ 1)")
    epocas = [e.get("epoca") for e in resumen.get("historial", [])]
    if epocas != list(range(1, len(epocas) + 1)):
        problemas.append(f"historial con huecos o duplicados: épocas {epocas}")
    if len(epocas) <= epoca:
        problemas.append(f"el historial tiene {len(epocas)} épocas: no se entrenó ninguna tras el corte")
    if resumen.get("epocas_entrenadas") != len(epocas):
        problemas.append(f"epocas_entrenadas = {resumen.get('epocas_entrenadas')}, pero el historial tiene {len(epocas)}")
    return problemas


def entorno_prueba_corte(aptitud: str, retardo: float = 1.0) -> dict[str, str]:
    """Variables de entorno para la prueba de corte de una búsqueda.

    La aptitud falsa es instantánea: sin retardo la búsqueda terminaría antes de
    poder cortarla. Con la aptitud real (y en el entrenamiento) no hace falta nada.
    """
    return {VARIABLE_RETARDO_FALSA: str(retardo)} if aptitud == "falsa" else {}


def cortar_entorno_colab(espera: float = 300.0) -> None:
    """*Desconectar y borrar entorno de ejecución* desde código (solo en Colab).

    Primero ``drive.flush_and_unmount()``, para que Drive sincronice lo que
    escribió el subproceso y el marcador; después ``runtime.unassign()``. Si a los
    ``espera`` segundos la sesión sigue viva, se detiene con un error.
    """
    from google.colab import drive, runtime  # type: ignore[import-not-found]

    print("Sincronizando Drive (flush_and_unmount) y cortando el entorno (runtime.unassign)...", flush=True)
    drive.flush_and_unmount()
    runtime.unassign()
    time.sleep(espera)
    raise ErrorEjecutor(
        "runtime.unassign() no cortó la sesión. Córtala a mano (Entorno de ejecución → Desconectar y borrar "
        "entorno de ejecución) y después vuelve a ejecutar todo: el marcador ya está en Drive."
    )


def ejecutar_prueba_corte(
    comando: list[str],
    carpeta: str | Path,
    rutas: RutasEjecutor,
    objetivo: ObjetivoCorte,
    cortar: Callable[[], None] | None = None,
    intervalo: float = 2.0,
    mostrar: bool = True,
    entorno: dict[str, str] | None = None,
) -> ResultadoPruebaCorte:
    """Lanza ``comando`` como parte de la prueba de corte.

    Sin marcador en Drive (primera ejecución): vigila el subproceso, lo mata en el
    momento justo, escribe el marcador y llama a ``cortar`` (en Colab,
    ``cortar_entorno_colab``; ``None`` en modo local, donde matar el subproceso ya
    es el corte simulado). Lanza ``ErrorEjecutor`` si el proceso termina antes de
    poder cortarlo.

    Con marcador (al relanzar): ejecuta sin cortar, verifica la reanudación,
    imprime el veredicto y borra el marcador. No lanza si la verificación falla:
    el llamante la registra y después se detiene (el notebook lanza ``PruebaCorteFallida``).

    ``entorno`` añade variables de entorno al subproceso (p. ej., ``entorno_prueba_corte``).
    """
    ruta_marcador = ruta_marcador_corte(rutas, objetivo.clave)
    marcador = leer_marcador_corte(ruta_marcador)

    if marcador is not None:
        print(f"Prueba de corte: hay un corte pendiente ({ruta_marcador.name}); se verifica la reanudación.\n")
        guardadas_al_relanzar = contar_evaluaciones(objetivo.archivo) if objetivo.tarea == "busqueda" else 0
        resultado = ejecutar_vigilado(comando, carpeta, None, intervalo, mostrar, entorno)
        if objetivo.tarea == "busqueda":
            problemas = verificar_reanudacion_busqueda(
                marcador,
                resultado.salida,
                resultado.codigo,
                guardadas_al_relanzar,
                contar_evaluaciones(objetivo.archivo),
                objetivo.total_esperado,
            )
        else:
            problemas = verificar_reanudacion_entrenamiento(
                marcador, resultado.salida, resultado.codigo, leer_historial_entrenamiento(objetivo.archivo)
            )
        borrar_marcador_corte(ruta_marcador)
        prueba = ResultadoPruebaCorte("verificacion", resultado.codigo, resultado.salida, marcador, problemas)
        print(f"\n{prueba.veredicto}")
        return prueba

    guardadas_al_inicio = contar_evaluaciones(objetivo.archivo) if objetivo.tarea == "busqueda" else 0
    que = "evaluaciones nuevas guardadas" if objetivo.tarea == "busqueda" else "épocas completas"
    print(f"Prueba de corte: se cortará con {objetivo.n} {que} y el proceso aún en marcha.\n")
    resultado = ejecutar_vigilado(
        comando, carpeta, condicion_corte(objetivo, guardadas_al_inicio), intervalo, mostrar, entorno
    )
    if not resultado.cortado:
        raise ErrorEjecutor(
            f"Prueba de corte: el proceso terminó (código {resultado.codigo}) antes de llegar al corte. ¿Ya estaba "
            "hecho? Borra sus resultados en resultados_piloto/ de Drive (o usa otra semilla) o baja PRUEBA_CORTE."
        )
    marcador = {
        "tarea": objetivo.tarea,
        "clave": objetivo.clave,
        **objetivo.datos,
        "prueba_corte": objetivo.n,
        "archivo": str(objetivo.archivo),
        "guardadas_al_inicio": guardadas_al_inicio if objetivo.tarea == "busqueda" else None,
        **estado_al_corte(objetivo, resultado.salida),
        "total_esperado": objetivo.total_esperado,
        "hora_corte": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if objetivo.tarea == "entrenamiento" and not marcador["estado_guardado"]:
        raise ErrorEjecutor(
            f"Prueba de corte: tras matar el proceso no existe {ruta_estado_reanudacion(objetivo.archivo)}."
        )
    escribir_marcador_corte(ruta_marcador, marcador)
    hecho = (
        f"{marcador['guardadas_al_corte']} evaluaciones guardadas"
        if objetivo.tarea == "busqueda"
        else f"la época {marcador['epoca_al_corte']} completa"
    )
    print(f"\nPrueba de corte: proceso cortado con {hecho}. Marcador: {ruta_marcador}")
    if cortar is not None:
        cortar()
    return ResultadoPruebaCorte("corte", resultado.codigo, resultado.salida, marcador)
