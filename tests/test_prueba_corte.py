"""Prueba de corte automática del notebook ejecutor (``PRUEBA_CORTE``, issues 006 y 012).

La lógica vive en ``traduccion/ejecutor.py``: cuándo cortar a partir de los archivos
de Drive y de la salida, el marcador ``ejecuciones/corte_pendiente_<clave>.json`` y
la verificación tras relanzar. Las pruebas de extremo a extremo hacen lo que el
notebook en modo local: matan de verdad el subproceso en el momento justo, lo
relanzan y verifican la reanudación.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from tests.test_entrenamiento import CONFIGURACION_PEQUENA, artefactos  # noqa: F401 (fixture)
from traduccion import busqueda, ejecutor

RAIZ = Path(__file__).resolve().parent.parent
NOTEBOOK = RAIZ / "notebooks" / "ejecutor_colab.ipynb"


@pytest.fixture
def rutas(tmp_path):
    rutas = ejecutor.RutasEjecutor(tmp_path / "drive")
    rutas.crear()
    return rutas


# ---------------------------------------------------------------------------
# Lectura de la salida
# ---------------------------------------------------------------------------


def test_nuevas_en_ejecucion_lee_aleatoria_y_mmas():
    aleatoria = "Evaluación 3: mejor del fragmento = 0.5\nEvaluaciones del fragmento: 6 | nuevas en esta ejecución: 4\n"
    mmas = (
        "Evaluaciones nuevas de la corrida: 40 | caminos repetidos reutilizados: 2\n"
        "Evaluaciones nuevas en esta ejecución: 37 (el resto se recuperó de la caché)\n"
    )
    assert ejecutor.nuevas_en_ejecucion(aleatoria) == 4
    assert ejecutor.nuevas_en_ejecucion(mmas) == 37
    assert ejecutor.nuevas_en_ejecucion("nada") is None


def test_epocas_de_la_salida_del_entrenamiento():
    salida = (
        "  Reanudando desde la época 2/6 (mejor chrF de validación hasta ahora: 10.00, en la época 2).\n"
        "  época 3/6 | pérdida 4.000 | chrF validación 11.00 | sin mejora 0/3 | 5 s + 1 s\n"
        "  época 4/6 | pérdida 3.900 | chrF validación 11.50 (mejor, guardado) | sin mejora 0/3 | 5 s + 1 s\n"
    )
    assert ejecutor.epoca_reanudada(salida) == 2
    assert ejecutor.ultima_epoca_completa(salida) == 4
    assert ejecutor.epoca_reanudada("  época 1/2 | pérdida 1.0 |") is None
    assert ejecutor.ultima_epoca_completa("Par: en-la\n") == 0


# ---------------------------------------------------------------------------
# Objetivos y marcador
# ---------------------------------------------------------------------------


def test_objetivo_de_busqueda_piloto_y_total_del_fragmento(rutas):
    objetivo = ejecutor.objetivo_corte_busqueda(
        rutas, "aleatoria", 0, "en-la", "real", 1, 2, 3, presupuesto_tokens="minimo", presupuesto=6
    )
    assert objetivo.archivo == busqueda.ruta_resultados(rutas.resultados_piloto, "en-la", "real", "aleatoria", 0, 2, 3)
    assert objetivo.total_esperado == 2
    assert objetivo.clave == "busqueda_en-la_real_aleatoria_semilla0_fragmento2de3"

    mmas = ejecutor.objetivo_corte_busqueda(rutas, "mmas", 1, "en-la", "falsa", 5)
    assert mmas.archivo == rutas.resultados / "en-la" / "falsa" / "cache_aptitud.json"
    assert mmas.total_esperado is None


@pytest.mark.parametrize("n", [0, -1, 2.5, True, "1"])
def test_prueba_corte_debe_ser_entero_positivo(rutas, n):
    with pytest.raises(ejecutor.ErrorEjecutor, match="PRUEBA_CORTE"):
        ejecutor.objetivo_corte_busqueda(rutas, "aleatoria", 0, "en-la", "falsa", n)


def test_objetivo_de_busqueda_rechaza_defecto_y_cortes_sin_margen(rutas):
    with pytest.raises(ejecutor.ErrorEjecutor, match="defecto"):
        ejecutor.objetivo_corte_busqueda(rutas, "defecto", 0, "en-la", "falsa", 1)
    with pytest.raises(ejecutor.ErrorEjecutor, match="no deja evaluaciones"):
        ejecutor.objetivo_corte_busqueda(rutas, "aleatoria", 0, "en-la", "falsa", 3, presupuesto=3)


def test_objetivo_de_entrenamiento(rutas):
    objetivo = ejecutor.objetivo_corte_entrenamiento(rutas, "en-el", "defecto", 0, 1, max_epocas=2, n_validacion=200)
    assert objetivo.archivo == rutas.resultados_piloto / "modelos" / "en-el" / "defecto"
    assert ejecutor.ruta_estado_reanudacion(objetivo.archivo) == (
        rutas.resultados_piloto / "modelos" / "en-el" / "defecto.reanudacion" / "estado.pt"
    )
    with pytest.raises(ejecutor.ErrorEjecutor, match="menor que MAX_EPOCAS"):
        ejecutor.objetivo_corte_entrenamiento(rutas, "en-el", "defecto", 0, 2, max_epocas=2)


def test_marcador_se_escribe_lee_y_borra(rutas):
    ruta = ejecutor.ruta_marcador_corte(rutas, "busqueda_en-la_falsa_aleatoria_semilla0")
    assert ruta.parent == rutas.ejecuciones and ruta.name.startswith("corte_pendiente_")
    assert ejecutor.leer_marcador_corte(ruta) is None
    ejecutor.escribir_marcador_corte(ruta, {"guardadas_al_corte": 2})
    assert ejecutor.leer_marcador_corte(ruta) == {"guardadas_al_corte": 2}
    ejecutor.borrar_marcador_corte(ruta)
    ejecutor.borrar_marcador_corte(ruta)  # borrar dos veces no falla
    assert not ruta.exists()


def test_condicion_de_corte_de_la_busqueda_cuenta_desde_el_inicio(rutas):
    objetivo = ejecutor.objetivo_corte_busqueda(rutas, "mmas", 0, "en-la", "falsa", 2)
    debe_cortar = ejecutor.condicion_corte(objetivo, guardadas_al_inicio=3)
    for n, esperado in ((0, False), (4, False), (5, True)):
        busqueda.escribir_json_atomico(objetivo.archivo, {"resultados": {str(i): {} for i in range(n)}})
        assert debe_cortar("") is esperado


def test_condicion_de_corte_del_entrenamiento_exige_el_estado(rutas):
    objetivo = ejecutor.objetivo_corte_entrenamiento(rutas, "en-la", "mmas", 0, 1, max_epocas=3)
    debe_cortar = ejecutor.condicion_corte(objetivo)
    salida = "  época 1/3 | pérdida 5.000 | chrF validación 1.00\n"
    assert not debe_cortar(salida)  # sin estado.pt todavía
    estado = ejecutor.ruta_estado_reanudacion(objetivo.archivo)
    estado.parent.mkdir(parents=True)
    estado.write_bytes(b"estado")
    assert not debe_cortar("Par: en-la\n")
    assert debe_cortar(salida)


# ---------------------------------------------------------------------------
# Verificación tras relanzar
# ---------------------------------------------------------------------------


def test_verificacion_de_busqueda():
    marcador = {"guardadas_al_corte": 2}
    salida = "Evaluaciones del fragmento: 6 | nuevas en esta ejecución: 4\n"
    assert ejecutor.verificar_reanudacion_busqueda(marcador, salida, 0, 2, 6, 6) == []
    # Repitió evaluaciones (dice 6 nuevas cuando solo faltaban 4).
    repetidas = ejecutor.verificar_reanudacion_busqueda(marcador, salida.replace(": 4", ": 6"), 0, 2, 6, 6)
    assert any("esperadas 6 − 2 = 4" in p for p in repetidas)
    # Drive perdió una evaluación guardada antes del corte.
    assert any("al relanzar había 1" in p for p in ejecutor.verificar_reanudacion_busqueda(marcador, salida, 0, 1, 6, 6))
    # El proceso falló o no terminó con el total.
    assert any("código 1" in p for p in ejecutor.verificar_reanudacion_busqueda(marcador, salida, 1, 2, 6, 6))
    assert any("terminó con 5" in p for p in ejecutor.verificar_reanudacion_busqueda(marcador, salida, 0, 2, 5, 6))
    assert ejecutor.verificar_reanudacion_busqueda(marcador, "sin resumen", 0, 2, 6, 6)
    # MMAS (sin total conocido): basta con que las nuevas sean las que faltaban.
    assert ejecutor.verificar_reanudacion_busqueda(marcador, salida, 0, 2, 6) == []


def _resumen(epocas, reanudaciones=1, motivo="tope_epocas"):
    return {
        "historial": [{"epoca": e} for e in epocas],
        "epocas_entrenadas": len(epocas),
        "reanudaciones": reanudaciones,
        "motivo_parada": motivo,
    }


def test_verificacion_de_entrenamiento():
    marcador = {"epoca_al_corte": 1}
    salida = "  Reanudando desde la época 1/2 (mejor chrF ...).\n  época 2/2 | pérdida 4.0 |\n"
    assert ejecutor.verificar_reanudacion_entrenamiento(marcador, salida, 0, _resumen([1, 2])) == []

    def problemas(**cambios):
        argumentos = {"salida": salida, "codigo": 0, "resumen": _resumen([1, 2]), **cambios}
        return " | ".join(ejecutor.verificar_reanudacion_entrenamiento(marcador, **argumentos))

    assert "empezó desde cero" in problemas(salida="  época 1/2 |\n  época 2/2 |\n")
    assert "reanudó desde la época 0" in problemas(salida=salida.replace("época 1/2 (", "época 0/2 ("))
    assert "reanudaciones = 0" in problemas(resumen=_resumen([1, 2], reanudaciones=0))
    assert "huecos o duplicados" in problemas(resumen=_resumen([1, 1, 2]))
    assert "huecos o duplicados" in problemas(resumen=_resumen([1, 3]))
    assert "no terminó" in problemas(resumen=_resumen([1, 2], motivo=None))
    assert "ninguna tras el corte" in problemas(resumen=_resumen([1]))
    assert "no hay entrenamiento.json" in problemas(resumen=None)
    assert "código 2" in problemas(codigo=2)


def test_veredicto_y_registro():
    superada = ejecutor.ResultadoPruebaCorte("verificacion", 0, "", {"a": 1})
    fallida = ejecutor.ResultadoPruebaCorte("verificacion", 0, "", {}, ["algo"])
    assert superada.superada and superada.veredicto == ejecutor.PRUEBA_SUPERADA
    assert not fallida.superada and fallida.veredicto == f"{ejecutor.PRUEBA_FALLIDA}: algo"
    assert superada.a_registro()["marcador"] == {"a": 1}
    assert not ejecutor.ResultadoPruebaCorte("corte", 1, "", {}).superada


# ---------------------------------------------------------------------------
# Ejecución vigilada
# ---------------------------------------------------------------------------


def test_ejecutar_vigilado_captura_la_salida_sin_cortar(tmp_path, capsys):
    resultado = ejecutor.ejecutar_vigilado([sys.executable, "-c", "print('árbol'); raise SystemExit(3)"], tmp_path)
    assert (resultado.codigo, resultado.cortado) == (3, False)
    assert "árbol" in resultado.salida and "árbol" in capsys.readouterr().out


def test_ejecutar_vigilado_mata_el_proceso_cuando_toca(tmp_path):
    codigo = "import time\nfor i in range(1000):\n    print(f'paso {i}', flush=True)\n    time.sleep(0.05)\n"
    resultado = ejecutor.ejecutar_vigilado(
        [sys.executable, "-c", codigo], tmp_path, lambda salida: "paso 3" in salida, intervalo=0.05, mostrar=False
    )
    assert resultado.cortado and resultado.codigo != 0
    assert "paso 3" in resultado.salida and "paso 100" not in resultado.salida


def test_ejecutar_vigilado_no_cuenta_como_corte_si_termino_solo(tmp_path):
    resultado = ejecutor.ejecutar_vigilado(
        [sys.executable, "-c", "print('fin')"], tmp_path, lambda salida: False, intervalo=0.05, mostrar=False
    )
    assert not resultado.cortado and resultado.codigo == 0


# ---------------------------------------------------------------------------
# De extremo a extremo: búsqueda con la aptitud falsa (lenta a propósito)
# ---------------------------------------------------------------------------


def _prueba(comando, rutas, objetivo, segundos, **opciones):
    """Prueba de corte con la aptitud falsa ralentizada (como en el notebook), para que dé tiempo a cortar."""
    entorno = ejecutor.entorno_prueba_corte("falsa", segundos)
    return ejecutor.ejecutar_prueba_corte(
        comando, RAIZ, rutas, objetivo, intervalo=0.05, mostrar=False, entorno=entorno, **opciones
    )


def test_busqueda_aleatoria_cortada_y_relanzada(rutas):
    comando = ejecutor.comando_busqueda(RAIZ, rutas, "aleatoria", 0, "en-la", "falsa", presupuesto=6)
    objetivo = ejecutor.objetivo_corte_busqueda(rutas, "aleatoria", 0, "en-la", "falsa", 2, presupuesto=6)
    cortes = []

    corte = _prueba(comando, rutas, objetivo, 0.4, cortar=lambda: cortes.append(1))
    assert corte.fase == "corte" and cortes == [1]
    marcador = ejecutor.leer_marcador_corte(ejecutor.ruta_marcador_corte(rutas, objetivo.clave))
    assert marcador == corte.marcador
    assert 2 <= marcador["guardadas_al_corte"] < 6
    assert marcador["guardadas_al_corte"] == ejecutor.contar_evaluaciones(objetivo.archivo)
    assert (marcador["tarea"], marcador["metodo"], marcador["semilla"]) == ("busqueda", "aleatoria", 0)

    verificacion = _prueba(comando, rutas, objetivo, 0.4, cortar=lambda: cortes.append(2))
    assert verificacion.superada, verificacion.problemas
    assert cortes == [1]  # al relanzar no se vuelve a cortar
    assert ejecutor.nuevas_en_ejecucion(verificacion.salida) == 6 - marcador["guardadas_al_corte"]
    assert ejecutor.contar_evaluaciones(objetivo.archivo) == 6
    assert not ejecutor.ruta_marcador_corte(rutas, objetivo.clave).exists()


def test_busqueda_mmas_cortada_y_relanzada(rutas):
    comando = ejecutor.comando_busqueda(RAIZ, rutas, "mmas", 0, "en-la", "falsa")
    objetivo = ejecutor.objetivo_corte_busqueda(rutas, "mmas", 0, "en-la", "falsa", 3)

    corte = _prueba(comando, rutas, objetivo, 0.1)
    assert corte.fase == "corte" and 3 <= corte.marcador["guardadas_al_corte"] < busqueda.PRESUPUESTO_POR_DEFECTO

    verificacion = _prueba(comando, rutas, objetivo, 0.1)
    assert verificacion.superada, verificacion.problemas
    assert "Evaluaciones nuevas de la corrida: 40" in verificacion.salida


def test_prueba_falla_si_drive_pierde_lo_guardado(rutas):
    comando = ejecutor.comando_busqueda(RAIZ, rutas, "aleatoria", 0, "en-la", "falsa", presupuesto=6)
    objetivo = ejecutor.objetivo_corte_busqueda(rutas, "aleatoria", 0, "en-la", "falsa", 2, presupuesto=6)
    _prueba(comando, rutas, objetivo, 0.3)

    # Drive "no sincronizó" la última evaluación antes del corte.
    datos = json.loads(objetivo.archivo.read_text(encoding="utf-8"))
    datos["resultados"].popitem()
    busqueda.escribir_json_atomico(objetivo.archivo, datos)

    verificacion = _prueba(comando, rutas, objetivo, 0.3)
    assert not verificacion.superada
    assert any("al relanzar había" in p for p in verificacion.problemas)
    assert verificacion.veredicto.startswith(ejecutor.PRUEBA_FALLIDA)
    assert not ejecutor.ruta_marcador_corte(rutas, objetivo.clave).exists()  # no se queda colgado


def test_prueba_avisa_si_no_hay_nada_que_cortar(rutas):
    comando = ejecutor.comando_busqueda(RAIZ, rutas, "aleatoria", 0, "en-la", "falsa", presupuesto=4)
    objetivo = ejecutor.objetivo_corte_busqueda(rutas, "aleatoria", 0, "en-la", "falsa", 1, presupuesto=4)
    ejecutor.ejecutar_con_salida(comando, RAIZ)  # la búsqueda ya estaba hecha
    with pytest.raises(ejecutor.ErrorEjecutor, match="antes de llegar al corte"):
        ejecutor.ejecutar_prueba_corte(comando, RAIZ, rutas, objetivo, intervalo=0.05, mostrar=False)
    assert not ejecutor.ruta_marcador_corte(rutas, objetivo.clave).exists()


# ---------------------------------------------------------------------------
# De extremo a extremo: entrenamiento completo en CPU con datos sintéticos
# ---------------------------------------------------------------------------


def test_entrenamiento_cortado_y_relanzado(artefactos, rutas):  # noqa: F811
    shutil.copytree(artefactos, rutas.artefactos, dirs_exist_ok=True)
    cache = rutas.resultados / "en-la" / "real" / "cache_aptitud.json"
    busqueda.escribir_json_atomico(
        cache, {"resultados": {"a": {"configuracion": CONFIGURACION_PEQUENA, "aptitud": 0.3, "estado": "ok"}}}
    )
    comando = ejecutor.comando_entrenamiento(RAIZ, rutas, "en-la", "mmas", max_epocas=3)
    comando += ["--dispositivo", "cpu", "--tokens-por-lote", "512", "--paciencia", "10"]
    objetivo = ejecutor.objetivo_corte_entrenamiento(rutas, "en-la", "mmas", 0, 1, max_epocas=3)

    corte = ejecutor.ejecutar_prueba_corte(comando, RAIZ, rutas, objetivo, intervalo=0.5, mostrar=False)
    assert corte.fase == "corte"
    assert corte.marcador["epoca_al_corte"] == 1 and corte.marcador["estado_guardado"]
    cortado = ejecutor.leer_historial_entrenamiento(objetivo.archivo)
    assert "motivo_parada" not in cortado
    assert ejecutor.entrenamiento_terminado(rutas, "en-la", "mmas", piloto=True) is None  # el notebook lo relanzará

    verificacion = ejecutor.ejecutar_prueba_corte(comando, RAIZ, rutas, objetivo, intervalo=0.5, mostrar=False)
    assert verificacion.superada, verificacion.problemas
    assert "Reanudando desde la época 1/3" in verificacion.salida
    resumen = ejecutor.entrenamiento_terminado(rutas, "en-la", "mmas", piloto=True)
    assert resumen["reanudaciones"] == 1 and [e["epoca"] for e in resumen["historial"]] == [1, 2, 3]


# ---------------------------------------------------------------------------
# Notebook
# ---------------------------------------------------------------------------


def test_notebook_tiene_la_prueba_de_corte_desactivada_y_limpio():
    texto = NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(texto)
    configuracion = "".join(nb["cells"][2]["source"])
    espacio: dict = {"sys": sys}
    exec(compile(configuracion, "configuracion", "exec"), espacio)
    assert espacio["PRUEBA_CORTE"] is None
    codigo = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for nombre in ("ejecutar_prueba_corte", "objetivo_corte_busqueda", "objetivo_corte_entrenamiento",
                   "cortar_entorno_colab", "PruebaCorteFallida", "CorteSimulado"):  # fmt: skip
        assert nombre in codigo
    for celda in nb["cells"]:
        if celda["cell_type"] == "code":
            assert celda["outputs"] == [] and celda["execution_count"] is None


def test_entorno_de_la_prueba_solo_ralentiza_la_aptitud_falsa():
    assert ejecutor.entorno_prueba_corte("real") == {}
    assert ejecutor.entorno_prueba_corte("falsa", 0.5) == {busqueda.VARIABLE_RETARDO_FALSA: "0.5"}
