"""Prototipo de traducción español → latín / griego con los finalistas entrenados.

Flujo (traducción pivote, como se decidió al inicio del proyecto):

1. **Español → inglés** con un modelo preentrenado de Hugging Face
   (``Helsinki-NLP/opus-mt-es-en`` por defecto). Los corpus del proyecto están en
   inglés, así que nuestros modelos traducen desde el inglés.
2. **Inglés → latín / griego** con cada finalista entrenado (``defecto``,
   ``aleatoria``, ``mmas``), preparando la entrada **exactamente como en el
   entrenamiento**: ``datos.normalizar_texto`` (NFC, espacios, minúsculas) y
   ``[bos] + piezas + [eos]`` con el tokenizador SentencePiece del par. Se decodifica
   con la misma búsqueda en haz de la evaluación final (haz 5, penalización 1.0).

Esta es la lógica, sin interfaz; ``prototipo.py`` (raíz del repositorio) le pone
una interfaz web con Gradio.

Uso desde Python::

    from traduccion.prototipo import Traductor
    traductor = Traductor("resultados/modelos", carpeta_artefactos="artefactos")
    salida = traductor.traducir("La niña lee un libro en el jardín.")
    salida["ingles"]                              # traducción pivote
    salida["traducciones"]["en-la"]["mmas"]       # {"texto": ..., "segundos": ...}
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

from . import busqueda, evaluacion
from . import datos as modulo_datos
from . import entrenamiento as modulo_entrenamiento
from . import entrenamiento_completo

#: Modelo preentrenado para la traducción pivote español → inglés.
MODELO_PIVOTE = "Helsinki-NLP/opus-mt-es-en"

#: Nombres legibles para la interfaz.
NOMBRES_PARES = {"en-la": "Latín", "en-el": "Griego moderno"}
NOMBRES_MODELOS = {"defecto": "Por defecto", "aleatoria": "Búsqueda aleatoria", "mmas": "MMAS"}

#: Límite de longitud de la entrada, en caracteres, para no saturar la GPU con un texto largo.
MAX_CARACTERES = 2000

#: Una función que traduce una lista de textos (se usa para el pivote).
FuncionTraduccion = Callable[[Sequence[str]], list[str]]


class ErrorPrototipo(RuntimeError):
    """Error de configuración del prototipo (faltan modelos o tokenizadores)."""


def dividir_oraciones(texto: str) -> list[str]:
    """Separa el texto en líneas no vacías: cada línea se traduce por separado.

    Los modelos se entrenaron con oraciones sueltas (hasta 160 piezas en latín y
    128 en griego), así que un párrafo largo de una sola línea se traduciría peor.
    """
    return [linea.strip() for linea in str(texto).splitlines() if linea.strip()]


def pivote_huggingface(nombre: str = MODELO_PIVOTE, dispositivo: str | torch.device | None = None) -> FuncionTraduccion:
    """Traductor español → inglés preentrenado (Marian de Helsinki-NLP), cargado una vez."""
    from transformers import MarianMTModel, MarianTokenizer

    dispositivo = modulo_entrenamiento.elegir_dispositivo(dispositivo)
    tokenizador = MarianTokenizer.from_pretrained(nombre)
    modelo = MarianMTModel.from_pretrained(nombre).to(dispositivo).eval()

    def traducir(textos: Sequence[str]) -> list[str]:
        if not textos:
            return []
        entrada = tokenizador(list(textos), return_tensors="pt", padding=True, truncation=True).to(dispositivo)
        with torch.inference_mode():
            salida = modelo.generate(**entrada, num_beams=4, max_new_tokens=256)
        return tokenizador.batch_decode(salida, skip_special_tokens=True)

    return traducir


class Traductor:
    """Carga los finalistas disponibles y traduce español → inglés → latín / griego.

    ``carpeta_modelos`` es ``resultados/modelos`` (con ``<par>/<nombre>/`` dentro).
    Se cargan todos los finalistas que existan para los ``pares`` pedidos; los que
    falten se informan en ``faltantes`` y no impiden usar los demás. Cada modelo
    se comprueba contra el tokenizador (MD5 de su huella), como en la evaluación.

    ``pivote`` es la función español → inglés; por defecto se carga
    ``MODELO_PIVOTE`` de Hugging Face la primera vez que hace falta.
    """

    def __init__(
        self,
        carpeta_modelos: str | Path,
        *,
        carpeta_artefactos: str | Path | None = None,
        pares: Iterable[str] = ("en-la", "en-el"),
        dispositivo: str | torch.device | None = None,
        tamano_haz: int = evaluacion.TAMANO_HAZ,
        pivote: FuncionTraduccion | None = None,
    ):
        self.dispositivo = modulo_entrenamiento.elegir_dispositivo(dispositivo)
        self.fp16 = self.dispositivo.type == "cuda"
        self.tamano_haz = tamano_haz
        self._pivote = pivote
        self.modelos: dict[str, dict[str, Any]] = {}
        self.metadatos: dict[str, dict[str, dict[str, Any]]] = {}
        self.tokenizadores: dict[str, Any] = {}
        self.faltantes: list[str] = []

        for par in pares:
            if par not in busqueda.PARES:
                raise ValueError(f"Par desconocido: {par!r}. Opciones: {busqueda.PARES}")
            ruta_tokenizador = modulo_datos.rutas_artefactos(par, carpeta_artefactos).tokenizador
            carpetas = {nombre: Path(carpeta_modelos) / par / nombre for nombre in evaluacion.CONFIGURACIONES_PRUEBA}
            disponibles = {n: c for n, c in carpetas.items() if (c / entrenamiento_completo.NOMBRE_METADATOS).is_file()}
            self.faltantes += [f"{par}/{n}" for n in carpetas if n not in disponibles]
            if not disponibles:
                continue
            if not ruta_tokenizador.is_file():
                raise ErrorPrototipo(f"Falta el tokenizador de {par}: {ruta_tokenizador}")
            sp = entrenamiento_completo._cargar_tokenizador_verificado(ruta_tokenizador)
            md5 = busqueda.md5_archivo(ruta_tokenizador)
            self.tokenizadores[par] = sp
            for nombre, carpeta in disponibles.items():
                modelo, metadatos = entrenamiento_completo.cargar_punto_de_control(carpeta, self.dispositivo)
                md5_modelo = (metadatos.get("huella") or {}).get("md5_tokenizador")
                if md5_modelo is not None and md5_modelo != md5:
                    raise ErrorPrototipo(
                        f"El modelo {par}/{nombre} se entrenó con otro tokenizador (MD5 {md5_modelo}; el de {ruta_tokenizador} es {md5})."
                    )
                self.modelos.setdefault(par, {})[nombre] = modelo
                self.metadatos.setdefault(par, {})[nombre] = metadatos
        if not self.modelos:
            raise ErrorPrototipo(
                f"No se encontró ningún modelo en {carpeta_modelos} (se buscan <par>/<defecto|aleatoria|mmas>/metadatos.json)."
            )

    # ------------------------------------------------------------------ pivote

    def pivote(self, textos: Sequence[str]) -> list[str]:
        """Español → inglés. Carga el modelo preentrenado la primera vez."""
        if self._pivote is None:
            self._pivote = pivote_huggingface(dispositivo=self.dispositivo)
        return list(self._pivote(list(textos)))

    # ------------------------------------------------------------- inglés → x

    def preparar_entrada(self, par: str, oraciones_en: Sequence[str]) -> modulo_datos.Particion:
        """Entrada como en el entrenamiento: texto normalizado y ``[bos] + piezas + [eos]``."""
        sp = self.tokenizadores[par]
        limite = modulo_datos.MAX_LEN.get(par, 160) - 2
        entradas = [
            [modulo_datos.BOS] + sp.encode(modulo_datos.normalizar_texto(o))[:limite] + [modulo_datos.EOS]
            for o in oraciones_en
        ]
        etiquetas_vacias = [[modulo_datos.BOS, modulo_datos.EOS] for _ in entradas]
        return modulo_datos.Particion(entradas, etiquetas_vacias, None)

    def traducir_ingles(self, oraciones_en: Sequence[str], par: str, nombre: str) -> list[str]:
        """Traduce oraciones en inglés con un finalista (haz como en la evaluación final)."""
        if par not in self.modelos or nombre not in self.modelos[par]:
            raise ErrorPrototipo(f"No hay modelo {par}/{nombre}.")
        if not oraciones_en:
            return []
        particion = self.preparar_entrada(par, oraciones_en)
        return entrenamiento_completo.decodificar(
            self.modelos[par][nombre],
            particion,
            self.tokenizadores[par],
            self.dispositivo,
            self.fp16,
            modulo_datos.MAX_LEN.get(par, 160),
            self.tamano_haz,
        )

    # -------------------------------------------------------------- completo

    def traducir(
        self,
        texto: str,
        *,
        pares: Iterable[str] | None = None,
        texto_en_ingles: bool = False,
    ) -> dict[str, Any]:
        """Español (o inglés, con ``texto_en_ingles``) → inglés → cada finalista.

        Devuelve ``{"oraciones", "ingles", "ingles_oraciones", "segundos_pivote",
        "traducciones": {par: {nombre: {"texto", "oraciones", "segundos"}}}}``.
        """
        texto = str(texto or "")
        if len(texto) > MAX_CARACTERES:
            raise ValueError(f"El texto tiene {len(texto)} caracteres; el máximo es {MAX_CARACTERES}.")
        oraciones = dividir_oraciones(texto)
        if not oraciones:
            raise ValueError("Escribe al menos una oración.")

        inicio = time.perf_counter()
        ingles = list(oraciones) if texto_en_ingles else self.pivote(oraciones)
        segundos_pivote = 0.0 if texto_en_ingles else time.perf_counter() - inicio

        traducciones: dict[str, dict[str, dict[str, Any]]] = {}
        for par in pares if pares is not None else self.modelos:
            for nombre in evaluacion.CONFIGURACIONES_PRUEBA:
                if nombre not in self.modelos.get(par, {}):
                    continue
                inicio = time.perf_counter()
                salida = self.traducir_ingles(ingles, par, nombre)
                traducciones.setdefault(par, {})[nombre] = {
                    "texto": "\n".join(salida),
                    "oraciones": salida,
                    "segundos": time.perf_counter() - inicio,
                }
        return {
            "oraciones": oraciones,
            "ingles": "\n".join(ingles),
            "ingles_oraciones": ingles,
            "segundos_pivote": segundos_pivote,
            "traducciones": traducciones,
        }

    def descripcion(self) -> list[dict[str, Any]]:
        """Resumen de los modelos cargados (para mostrar en la interfaz)."""
        filas = []
        for par, modelos in self.metadatos.items():
            for nombre, meta in modelos.items():
                filas.append(
                    {
                        "par": par,
                        "modelo": nombre,
                        "parametros_m": round((meta.get("parametros") or 0) / 1e6, 1),
                        "epoca": meta.get("epoca"),
                        "chrf_validacion": meta.get("chrf_validacion"),
                        "configuracion": meta.get("configuracion"),
                    }
                )
        return filas


def tabla_markdown(resultado: Mapping[str, Any], metadatos: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None) -> str:
    """Tabla Markdown de las traducciones de cada finalista (para la interfaz)."""
    lineas = ["| Idioma | Modelo | Traducción | Tiempo |", "|---|---|---|---|"]
    for par, modelos in resultado["traducciones"].items():
        for nombre, salida in modelos.items():
            texto = salida["texto"].replace("|", "\\|").replace("\n", "<br>") or "*(vacía)*"
            lineas.append(
                f"| {NOMBRES_PARES.get(par, par)} | {NOMBRES_MODELOS.get(nombre, nombre)} | {texto} | {salida['segundos']:.2f} s |"
            )
    return "\n".join(lineas)
