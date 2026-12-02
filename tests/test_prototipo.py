"""Pruebas del prototipo (traducción pivote + finalistas), con modelos diminutos en CPU."""

from __future__ import annotations

import json
import shutil

import pytest
import torch

from tests.test_entrenamiento import CONFIGURACION_PEQUENA, LOTE_PRUEBA, artefactos  # noqa: F401 (fixture)
from traduccion import datos, entrenamiento_completo, prototipo

#: Pivote falso: «traduce» al inglés con un diccionario fijo, sin descargar nada.
PIVOTE = {"La niña lee.": "The girl reads.", "El soldado lucha.": "The soldier fights."}


def pivote_falso(textos):
    return [PIVOTE.get(t, t) for t in textos]


@pytest.fixture(scope="module")
def modelos(artefactos, tmp_path_factory):  # noqa: F811
    """Dos finalistas de latín diminutos (defecto y mmas) en <salida>/modelos/en-la/."""
    salida = tmp_path_factory.mktemp("salida")
    for nombre in ("defecto", "mmas"):
        entrenamiento_completo.entrenar_completo(
            CONFIGURACION_PEQUENA, "en-la", nombre, 0, salida=salida, max_epocas=1,
            carpeta_artefactos=artefactos, tokens_por_lote=LOTE_PRUEBA, dispositivo="cpu",
        )  # fmt: skip
    return salida / "modelos"


@pytest.fixture(scope="module")
def traductor(modelos, artefactos):  # noqa: F811
    return prototipo.Traductor(modelos, carpeta_artefactos=artefactos, dispositivo="cpu", pivote=pivote_falso)


def test_carga_los_finalistas_disponibles_e_informa_los_que_faltan(traductor):
    assert set(traductor.modelos) == {"en-la"}
    assert set(traductor.modelos["en-la"]) == {"defecto", "mmas"}
    assert "en-la/aleatoria" in traductor.faltantes and "en-el/mmas" in traductor.faltantes
    filas = traductor.descripcion()
    assert {f["modelo"] for f in filas} == {"defecto", "mmas"} and all(f["chrf_validacion"] is not None for f in filas)


def test_la_entrada_se_prepara_igual_que_en_el_entrenamiento(traductor, artefactos):  # noqa: F811
    """Texto de validación destokenizado → preparar_entrada → los mismos ids que se usaron al entrenar."""
    rutas = datos.rutas_artefactos("en-la", artefactos)
    validacion = datos.cargar_particion(rutas.datos, "validation")
    sp = traductor.tokenizadores["en-la"]
    for ids in validacion.input_ids[:20]:
        texto = sp.decode(ids[1:-1])
        assert traductor.preparar_entrada("en-la", [texto]).input_ids[0] == ids
    # Mayúsculas y espacios de más dan la misma entrada (se normaliza como en el notebook).
    a = traductor.preparar_entrada("en-la", ["The  GIRL reads."]).input_ids
    b = traductor.preparar_entrada("en-la", ["the girl reads."]).input_ids
    assert a == b and a[0][0] == datos.BOS and a[0][-1] == datos.EOS


def test_traduce_igual_que_la_evaluacion_final(traductor, artefactos):  # noqa: F811
    rutas = datos.rutas_artefactos("en-la", artefactos)
    validacion = datos.cargar_particion(rutas.datos, "validation")
    sp = traductor.tokenizadores["en-la"]
    textos = [sp.decode(ids[1:-1]) for ids in validacion.input_ids[:8]]
    esperado = entrenamiento_completo.decodificar(
        traductor.modelos["en-la"]["mmas"],
        datos.Particion(validacion.input_ids[:8], validacion.labels[:8]),
        sp, torch.device("cpu"), False, datos.MAX_LEN["en-la"], 5,
    )  # fmt: skip
    assert traductor.traducir_ingles(textos, "en-la", "mmas") == esperado


def test_traduccion_completa_con_pivote(traductor):
    r = traductor.traducir("La niña lee.\n\n  El soldado lucha.  ")
    assert r["oraciones"] == ["La niña lee.", "El soldado lucha."]
    assert r["ingles_oraciones"] == ["The girl reads.", "The soldier fights."]
    assert set(r["traducciones"]["en-la"]) == {"defecto", "mmas"}
    for salida in r["traducciones"]["en-la"].values():
        assert len(salida["oraciones"]) == 2 and salida["segundos"] >= 0
        assert salida["texto"] == "\n".join(salida["oraciones"])


def test_texto_ya_en_ingles_omite_el_pivote(traductor):
    llamadas = []
    traductor_espia = prototipo.Traductor.__new__(prototipo.Traductor)
    traductor_espia.__dict__.update(traductor.__dict__)
    traductor_espia._pivote = lambda textos: llamadas.append(textos) or textos
    r = traductor_espia.traducir("The girl reads.", texto_en_ingles=True)
    assert llamadas == [] and r["ingles"] == "The girl reads." and r["segundos_pivote"] == 0.0


def test_entradas_invalidas(traductor):
    with pytest.raises(ValueError, match="al menos una"):
        traductor.traducir("   \n  ")
    with pytest.raises(ValueError, match="máximo"):
        traductor.traducir("a" * (prototipo.MAX_CARACTERES + 1))
    with pytest.raises(prototipo.ErrorPrototipo):
        traductor.traducir_ingles(["x"], "en-el", "mmas")


def test_sin_modelos_o_con_otro_tokenizador_falla_con_claridad(modelos, artefactos, tmp_path):  # noqa: F811
    with pytest.raises(prototipo.ErrorPrototipo, match="ningún modelo"):
        prototipo.Traductor(tmp_path, carpeta_artefactos=artefactos, pivote=pivote_falso, dispositivo="cpu")
    copia = tmp_path / "modelos"
    shutil.copytree(modelos, copia)
    meta = copia / "en-la" / "mmas" / "metadatos.json"
    datos_meta = json.loads(meta.read_text(encoding="utf-8"))
    datos_meta["huella"]["md5_tokenizador"] = "otro"
    meta.write_text(json.dumps(datos_meta), encoding="utf-8")
    with pytest.raises(prototipo.ErrorPrototipo, match="tokenizador"):
        prototipo.Traductor(copia, carpeta_artefactos=artefactos, pivote=pivote_falso, dispositivo="cpu")


def test_tabla_markdown_escapa_y_nombra(traductor):
    r = {"traducciones": {"en-la": {"mmas": {"texto": "a | b\nc", "segundos": 0.5}}}}
    tabla = prototipo.tabla_markdown(r)
    assert "| Latín | MMAS | a \\| b<br>c | 0.50 s |" in tabla


def test_interfaz_se_construye(traductor):
    pytest.importorskip("gradio")
    import prototipo as app

    interfaz = app.construir_interfaz(traductor)
    assert interfaz is not None and "Traducción" in interfaz.title


def test_script_sin_modelos_termina_con_error_claro(tmp_path, capsys):
    import prototipo as app

    assert app.main(["--modelos", str(tmp_path), "--dispositivo", "cpu"]) == 2
    assert "ningún modelo" in capsys.readouterr().err


def test_notebook_de_colab_compila():
    import ast
    import json
    from pathlib import Path

    nb = json.loads((Path(__file__).resolve().parent.parent / "notebooks" / "prototipo_colab.ipynb").read_text(encoding="utf-8"))
    codigo = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for celda in codigo:
        ast.parse("\n".join(l for l in celda.split("\n") if not l.lstrip().startswith("!")))
    assert any("prototipo.py" in c and "--compartir" in c for c in codigo)
