"""Reanudación del entrenamiento completo tras un corte (issue 012, código del 009).

La prueba central entrena el mismo finalista dos veces: una de corrido y otra
cortada a mitad y relanzada. En CPU ambas deben dar exactamente el mismo historial
y los mismos pesos: reanudar equivale a no haberse cortado.
"""

from __future__ import annotations

import json

import pytest
import torch

import entrenar_final
from tests.test_entrenamiento import CONFIGURACION_PEQUENA, LOTE_PRUEBA, artefactos  # noqa: F401 (fixture)
from traduccion import entrenamiento as modulo_entrenamiento
from traduccion import entrenamiento_completo

EPOCAS = 3


class Corte(Exception):
    """Simula que Colab mata el proceso."""


def _entrenar(artefactos, salida, **opciones):
    opciones.setdefault("max_epocas", EPOCAS)
    opciones.setdefault("paciencia", 10)  # que no pare antes por paciencia
    return entrenamiento_completo.entrenar_completo(
        CONFIGURACION_PEQUENA,
        "en-la",
        "mmas",
        0,
        salida=salida,
        carpeta_artefactos=artefactos,
        tokens_por_lote=LOTE_PRUEBA,
        dispositivo="cpu",
        **opciones,
    )


def _cortar_en_la_validacion(monkeypatch, numero):
    """Lanza ``Corte`` en la ``numero``-ésima validación (la época ``numero`` se pierde)."""
    original = modulo_entrenamiento.calcular_chrf
    llamadas = {"n": 0}

    def con_corte(hipotesis, referencias):
        llamadas["n"] += 1
        if llamadas["n"] == numero:
            raise Corte()
        return original(hipotesis, referencias)

    monkeypatch.setattr(modulo_entrenamiento, "calcular_chrf", con_corte)


def _pesos(salida):
    modelo, _ = entrenamiento_completo.cargar_punto_de_control(
        entrenamiento_completo.carpeta_modelo(salida, "en-la", "mmas"), "cpu"
    )
    return modelo.state_dict()


@pytest.fixture(scope="module")
def de_corrido(artefactos, tmp_path_factory):  # noqa: F811
    salida = tmp_path_factory.mktemp("de_corrido")
    return salida, _entrenar(artefactos, salida)


def test_reanudar_equivale_a_no_cortar(artefactos, de_corrido, tmp_path, monkeypatch):  # noqa: F811
    salida_corrido, resumen_corrido = de_corrido

    _cortar_en_la_validacion(monkeypatch, EPOCAS)  # se pierde la última época
    with pytest.raises(Corte):
        _entrenar(artefactos, tmp_path)
    carpeta = entrenamiento_completo.carpeta_modelo(tmp_path, "en-la", "mmas")
    assert (entrenamiento_completo.carpeta_reanudacion(carpeta) / "estado.pt").is_file()
    cortado = json.loads((carpeta / "entrenamiento.json").read_text(encoding="utf-8"))
    assert cortado["epocas_entrenadas"] == EPOCAS - 1 and "motivo_parada" not in cortado

    monkeypatch.undo()
    mensajes = []
    resumen = _entrenar(artefactos, tmp_path, progreso=mensajes.append)

    assert resumen["reanudaciones"] == 1
    assert any("Reanudando desde la época 2" in m for m in mensajes)
    assert [e["epoca"] for e in resumen["historial"]] == list(range(1, EPOCAS + 1))
    assert [e["chrf_validacion"] for e in resumen["historial"]] == pytest.approx(
        [e["chrf_validacion"] for e in resumen_corrido["historial"]]
    )
    assert [e["perdida"] for e in resumen["historial"]] == pytest.approx(
        [e["perdida"] for e in resumen_corrido["historial"]]
    )
    assert resumen["pasos"] == resumen_corrido["pasos"]
    assert resumen["mejor_epoca"] == resumen_corrido["mejor_epoca"]
    pesos, pesos_corrido = _pesos(tmp_path), _pesos(salida_corrido)
    assert all(torch.equal(pesos[k], pesos_corrido[k]) for k in pesos_corrido)
    # Al terminar se borra el estado de reanudación.
    assert not entrenamiento_completo.carpeta_reanudacion(carpeta).exists()


def test_un_entrenamiento_terminado_no_se_repite(artefactos, de_corrido, monkeypatch):  # noqa: F811
    salida, resumen = de_corrido

    def prohibido(*args, **kwargs):
        raise AssertionError("no debía entrenar de nuevo")

    monkeypatch.setattr(modulo_entrenamiento, "_paso_de_entrenamiento", prohibido)
    mensajes = []
    otra_vez = _entrenar(artefactos, salida, progreso=mensajes.append)
    assert otra_vez["historial"] == resumen["historial"] and otra_vez["motivo_parada"] == resumen["motivo_parada"]
    assert any("ya había terminado" in m for m in mensajes)


def test_estado_de_otro_entrenamiento_se_rechaza(artefactos, tmp_path, monkeypatch):  # noqa: F811
    _cortar_en_la_validacion(monkeypatch, 2)
    with pytest.raises(Corte):
        _entrenar(artefactos, tmp_path)
    monkeypatch.undo()
    with pytest.raises(entrenamiento_completo.EstadoIncompatible, match="paciencia"):
        _entrenar(artefactos, tmp_path, paciencia=5)


def test_desde_cero_descarta_lo_anterior(artefactos, tmp_path, monkeypatch):  # noqa: F811
    _cortar_en_la_validacion(monkeypatch, 2)
    with pytest.raises(Corte):
        _entrenar(artefactos, tmp_path)
    monkeypatch.undo()
    resumen = _entrenar(artefactos, tmp_path, max_epocas=1, paciencia=5, desde_cero=True)
    assert resumen["reanudaciones"] == 0 and resumen["epocas_entrenadas"] == 1
    carpeta = entrenamiento_completo.carpeta_modelo(tmp_path, "en-la", "mmas")
    assert not entrenamiento_completo.carpeta_reanudacion(carpeta).exists()


def test_corte_justo_al_decidir_parar_termina_sin_entrenar_mas(artefactos, tmp_path, monkeypatch):  # noqa: F811
    """Si el corte llega tras guardar el estado de la última época, relanzar solo cierra."""
    import shutil

    original = shutil.rmtree

    def falla_al_limpiar(ruta, *args, **kwargs):
        if str(ruta).endswith(".reanudacion"):
            raise Corte()
        return original(ruta, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", falla_al_limpiar)
    with pytest.raises(Corte):
        _entrenar(artefactos, tmp_path, max_epocas=2)
    monkeypatch.undo()

    def prohibido(*args, **kwargs):
        raise AssertionError("no debía entrenar de nuevo")

    monkeypatch.setattr(modulo_entrenamiento, "_paso_de_entrenamiento", prohibido)
    resumen = _entrenar(artefactos, tmp_path, max_epocas=2)
    assert resumen["epocas_entrenadas"] == 2 and resumen["motivo_parada"] == "tope_epocas"


def test_entrenar_final_acepta_desde_cero(artefactos, tmp_path, capsys):  # noqa: F811
    comunes = ["--par", "en-la", "--salida", str(tmp_path), "--artefactos", str(artefactos), "--dispositivo", "cpu",
               "--tokens-por-lote", str(LOTE_PRUEBA), "--max-epocas", "1"]  # fmt: skip
    hiper = [f"--{clave}={valor}" for clave, valor in CONFIGURACION_PEQUENA.items()]
    assert entrenar_final.main(["entrenar", "--nombre", "mmas", *comunes, *hiper]) == 0
    capsys.readouterr()
    assert entrenar_final.main(["entrenar", "--nombre", "mmas", *comunes, *hiper]) == 0
    assert "ya había terminado" in capsys.readouterr().out
    assert entrenar_final.main(["entrenar", "--nombre", "mmas", "--desde-cero", *comunes, *hiper]) == 0
    assert "ya había terminado" not in capsys.readouterr().out


def test_el_estado_de_reanudacion_se_carga_en_cpu(artefactos, tmp_path, monkeypatch):  # noqa: F811
    """Cargado en la GPU, ocuparía ≈3 veces el modelo durante todo el entrenamiento (aviso de OOM en la T4)."""
    _cortar_en_la_validacion(monkeypatch, 2)
    with pytest.raises(Corte):
        _entrenar(artefactos, tmp_path)
    carpeta = entrenamiento_completo.carpeta_modelo(tmp_path, "en-la", "mmas")
    estado = entrenamiento_completo._cargar_estado(
        entrenamiento_completo.carpeta_reanudacion(carpeta) / "estado.pt", torch.device("cuda")
    )
    tensores = [v for v in estado["modelo"].values() if isinstance(v, torch.Tensor)]
    assert tensores and all(v.device.type == "cpu" for v in tensores)
