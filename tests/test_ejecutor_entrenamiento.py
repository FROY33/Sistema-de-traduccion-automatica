"""Pruebas del entrenamiento y la evaluación desde el ejecutor de Colab (issue 006, para 011 y 012)."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_entrenamiento import CONFIGURACION_PEQUENA, artefactos  # noqa: F401 (fixture)
from traduccion import datos, ejecutor

RAIZ = Path(__file__).resolve().parent.parent
NOTEBOOK = RAIZ / "notebooks" / "ejecutor_colab.ipynb"


@pytest.fixture
def rutas(tmp_path):
    rutas = ejecutor.RutasEjecutor(tmp_path / "drive")
    rutas.crear()
    return rutas


def _escribir_busqueda(rutas, nombre_archivo, configuracion, aptitud=0.3):
    ruta = rutas.resultados / "en-la" / "real" / nombre_archivo
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        json.dumps({"resultados": {"a": {"configuracion": configuracion, "aptitud": aptitud, "estado": "ok"}}}),
        encoding="utf-8",
    )
    return ruta


# ---------------------------------------------------------------------------
# Rutas y huella
# ---------------------------------------------------------------------------


def test_datos_de_entrenamiento_por_par(rutas):
    assert rutas.datos_entrenamiento("en-la") == rutas.datos("en-la")
    assert rutas.datos_entrenamiento("en-el") == rutas.artefactos / "datos" / "en_el_300k"
    assert ejecutor.CARPETA_SUBMUESTRA_GRIEGO == datos.CARPETA_SUBMUESTRA_GRIEGO


def test_clave_y_carpeta_de_huella_por_tarea(rutas):
    assert ejecutor.clave_huella("en-la", "entrenamiento") == "en-la"
    assert ejecutor.clave_huella("en-el", "busqueda") == "en-el"
    assert ejecutor.clave_huella("en-el", "entrenamiento") == "en-el-300k"
    assert ejecutor.clave_huella("en-el", "evaluacion") == "en-el-300k"
    assert ejecutor.carpeta_datos_tarea(rutas, "en-el", "busqueda") == rutas.datos("en-el")
    assert ejecutor.carpeta_datos_tarea(rutas, "en-el", "evaluacion") == rutas.datos_entrenamiento("en-el")
    with pytest.raises(ValueError):
        ejecutor.clave_huella("en-la", "otra")


def test_verificar_artefactos_con_otra_carpeta_de_datos(rutas):
    ejecutor.crear_artefactos_simulados(rutas, "en-el")
    submuestra = rutas.datos_entrenamiento("en-el")
    (submuestra / "train").mkdir(parents=True)
    (submuestra / "train" / "data.arrow").write_bytes(b"300k")
    esperada = ejecutor.huella_artefactos(rutas, "en-el", submuestra)
    assert esperada["md5_datos"] != ejecutor.huella_artefactos(rutas, "en-el")["md5_datos"]
    assert ejecutor.verificar_artefactos(rutas, "en-el", esperada, submuestra) == esperada
    with pytest.raises(ejecutor.ArtefactosNoCoinciden):
        ejecutor.verificar_artefactos(rutas, "en-el", esperada)  # datos completos: no coinciden


# ---------------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------------


def test_comando_entrenamiento_defecto(rutas):
    comando = ejecutor.comando_entrenamiento("/repo", rutas, "en-la", "defecto", python="python")
    assert comando[:3] == ["python", str(Path("/repo") / "entrenar_final.py"), "entrenar"]
    assert comando[comando.index("--nombre") + 1] == "defecto"
    assert comando[comando.index("--salida") + 1] == str(rutas.resultados)
    assert comando[comando.index("--datos") + 1] == str(rutas.datos("en-la"))
    assert "--desde" not in comando and "--max-epocas" not in comando


def test_comando_entrenamiento_mmas_griego_transfiere_desde_latin(rutas):
    with pytest.raises(ejecutor.ErrorEjecutor, match="noche 1"):
        ejecutor.comando_entrenamiento("/repo", rutas, "en-el", "mmas")
    cache = _escribir_busqueda(rutas, "cache_aptitud.json", CONFIGURACION_PEQUENA)
    comando = ejecutor.comando_entrenamiento("/repo", rutas, "en-el", "mmas")
    assert comando[comando.index("--desde") + 1] == str(cache)
    assert comando[comando.index("--datos") + 1] == str(rutas.datos_entrenamiento("en-el"))


def test_comando_entrenamiento_aleatoria_exige_la_fusion(rutas):
    with pytest.raises(ejecutor.ErrorEjecutor, match="fusionar"):
        ejecutor.comando_entrenamiento("/repo", rutas, "en-la", "aleatoria")
    fusion = _escribir_busqueda(rutas, "aleatoria_semilla0.json", CONFIGURACION_PEQUENA)
    comando = ejecutor.comando_entrenamiento("/repo", rutas, "en-la", "aleatoria")
    assert comando[comando.index("--desde") + 1] == str(fusion)
    with pytest.raises(ValueError):
        ejecutor.comando_entrenamiento("/repo", rutas, "en-la", "otro")


def test_prueba_de_humo_va_a_resultados_piloto(rutas):
    comando = ejecutor.comando_entrenamiento("/repo", rutas, "en-la", "defecto", max_epocas=1, n_validacion=200)
    assert comando[comando.index("--salida") + 1] == str(rutas.resultados_piloto)
    assert comando[comando.index("--max-epocas") + 1] == "1"
    assert comando[comando.index("--n-validacion") + 1] == "200"
    assert ejecutor.es_piloto_entrenamiento(None, None) is False
    assert ejecutor.es_piloto_entrenamiento(None, 200) is True


def test_comando_evaluacion(rutas):
    comando = ejecutor.comando_evaluacion("/repo", rutas, "en-el", python="python")
    assert comando[2] == "evaluar" and "--ter" not in comando
    assert comando[comando.index("--datos") + 1] == str(rutas.datos_entrenamiento("en-el"))
    piloto = ejecutor.comando_evaluacion("/repo", rutas, "en-la", piloto=True, incluir_ter=True)
    assert piloto[piloto.index("--salida") + 1] == str(rutas.resultados_piloto) and "--ter" in piloto


def test_entrenamiento_terminado_distingue_cortado_de_terminado(rutas):
    assert ejecutor.entrenamiento_terminado(rutas, "en-la", "mmas") is None
    carpeta = rutas.resultados / "modelos" / "en-la" / "mmas"
    carpeta.mkdir(parents=True)
    (carpeta / "metadatos.json").write_text("{}", encoding="utf-8")
    (carpeta / "entrenamiento.json").write_text(json.dumps({"historial": [{}]}), encoding="utf-8")
    assert ejecutor.entrenamiento_terminado(rutas, "en-la", "mmas") is None  # cortado a mitad
    (carpeta / "entrenamiento.json").write_text(json.dumps({"motivo_parada": "paciencia"}), encoding="utf-8")
    assert ejecutor.entrenamiento_terminado(rutas, "en-la", "mmas")["motivo_parada"] == "paciencia"
    assert ejecutor.entrenamiento_terminado(rutas, "en-la", "mmas", piloto=True) is None


def test_ejecutor_no_importa_dependencias_pesadas():
    """El notebook importa el ejecutor antes de instalar dependencias en Colab."""
    codigo = "import sys, traduccion.ejecutor; print(any(m in sys.modules for m in ('torch', 'datasets', 'sacrebleu', 'transformers')))"
    salida = subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, capture_output=True, text=True, check=True)
    assert salida.stdout.strip() == "False"


# ---------------------------------------------------------------------------
# Notebook
# ---------------------------------------------------------------------------


def _celdas_de_codigo():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_compila_y_ya_no_tiene_el_todo_del_009():
    celdas = _celdas_de_codigo()
    for codigo in celdas:
        ast.parse(codigo)
    todo = "\n".join(celdas)
    assert "TODO issue 009" not in todo and "NotImplementedError" not in todo
    for nombre in ("MODELO_A_ENTRENAR", "MAX_EPOCAS", "N_VALIDACION", "comando_entrenamiento", "comando_evaluacion"):
        assert nombre in todo


def test_huella_de_la_submuestra_griega_coincide_con_el_issue_007():
    configuracion = _celdas_de_codigo()[0]
    espacio: dict = {"sys": sys}
    exec(compile(configuracion, "configuracion", "exec"), espacio)
    huella = espacio["HUELLA_ESPERADA"]["en-el-300k"]
    issue = (RAIZ / "issues" / "done" / "007-revision-y-submuestra-griego.md").read_text(encoding="utf-8")
    fila = next(linea for linea in issue.splitlines() if linea.startswith("| `datos/en_el_300k`"))
    assert f"`{huella['md5_datos']}`" in fila
    assert f"{huella['bytes_datos']:,}".replace(",", " ") in fila
    assert huella["md5_tokenizador"] == espacio["HUELLA_ESPERADA"]["en-el"]["md5_tokenizador"]
    assert re.fullmatch(r"[0-9a-f]{32}", huella["md5_datos"])


# ---------------------------------------------------------------------------
# De extremo a extremo: lo que lanzaría el notebook, sobre una "carpeta de Drive" local
# ---------------------------------------------------------------------------


def test_entrenamiento_y_evaluacion_desde_el_ejecutor(artefactos, rutas):  # noqa: F811
    shutil.copytree(artefactos, rutas.artefactos, dirs_exist_ok=True)
    _escribir_busqueda(rutas, "cache_aptitud.json", CONFIGURACION_PEQUENA)

    entrenar = ejecutor.comando_entrenamiento(RAIZ, rutas, "en-la", "mmas", max_epocas=1)
    entrenar += ["--dispositivo", "cpu", "--tokens-por-lote", "512"]
    assert ejecutor.ejecutar_con_salida(entrenar, RAIZ) == 0

    resumen = ejecutor.entrenamiento_terminado(rutas, "en-la", "mmas", piloto=True)
    assert resumen is not None and resumen["epocas_entrenadas"] == 1
    assert ejecutor.entrenamiento_terminado(rutas, "en-la", "mmas") is None  # no tocó resultados/

    evaluar = ejecutor.comando_evaluacion(RAIZ, rutas, "en-la", piloto=True) + ["--dispositivo", "cpu", "--remuestreos", "10"]
    assert ejecutor.ejecutar_con_salida(evaluar, RAIZ) == 0
    prueba = json.loads((rutas.resultados_piloto / "prueba" / "resultados_prueba.json").read_text(encoding="utf-8"))
    assert [r["configuracion"] for r in prueba["resultados"]] == ["mmas"]


def test_en_griego_se_sube_el_tope_para_transferir_mmas_sin_cambios(rutas):
    from traduccion import modelo

    mmas_latin = {"d_model": 512, "heads": 8, "capas_codificador": 4, "capas_decodificador": 5, "multiplicador_ffn": 4,
                  "dropout": 0.3, "tasa_aprendizaje": 0.0005, "calentamiento": 500, "suavizado_etiquetas": 0.1}  # fmt: skip
    assert modelo.contar_parametros(mmas_latin, 8000) <= modelo.TOPE_PARAMETROS  # cabía en la búsqueda (latín)
    griego = modelo.contar_parametros(mmas_latin, 16000)
    assert modelo.TOPE_PARAMETROS < griego <= ejecutor.TOPE_PARAMETROS_GRIEGO  # en griego hace falta el tope alto

    _escribir_busqueda(rutas, "cache_aptitud.json", mmas_latin)
    comando = ejecutor.comando_entrenamiento("/repo", rutas, "en-el", "mmas")
    assert comando[comando.index("--tope-parametros") + 1] == str(ejecutor.TOPE_PARAMETROS_GRIEGO)
    assert "--tope-parametros" not in ejecutor.comando_entrenamiento("/repo", rutas, "en-la", "mmas")
