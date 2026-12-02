"""Prototipo web: traducción español → latín / griego con los finalistas del proyecto.

Escribe una o varias oraciones en español (una por línea). El prototipo:

1. las traduce al inglés con un modelo preentrenado (traducción pivote,
   ``Helsinki-NLP/opus-mt-es-en``);
2. pasa ese inglés a cada finalista entrenado (por defecto, búsqueda aleatoria y
   MMAS en latín; por defecto y MMAS transferida en griego);
3. muestra lado a lado la traducción de cada modelo y cuánto tardó.

Uso (desde la raíz del repositorio):

    python prototipo.py --modelos resultados/modelos --artefactos artefactos
    python prototipo.py --modelos /content/drive/.../resultados/modelos --artefactos /content/drive/.../artefactos --compartir

``--compartir`` crea un enlace público temporal (útil en Colab). Con
``--dispositivo cpu`` funciona sin GPU (más lento, pero sirve para oraciones cortas).
La lógica está en ``traduccion/prototipo.py``.
"""

from __future__ import annotations

import argparse
import sys

from traduccion import prototipo

EJEMPLOS = [
    "La niña lee un libro en el jardín.",
    "Los soldados defendieron la ciudad durante toda la noche.",
    "El maestro enseña a sus alumnos la historia de Roma.",
    "El Parlamento aprobó la propuesta de la Comisión.",
]


def construir_interfaz(traductor: prototipo.Traductor):
    """Interfaz de Gradio sobre un ``Traductor`` ya cargado."""
    import gradio as gr

    pares_disponibles = list(traductor.modelos)
    opciones_pares = [prototipo.NOMBRES_PARES[p] for p in pares_disponibles]
    a_par = {prototipo.NOMBRES_PARES[p]: p for p in pares_disponibles}

    def traducir(texto: str, idiomas: list[str], ya_en_ingles: bool):
        if not idiomas:
            raise gr.Error("Elige al menos un idioma de destino.")
        try:
            r = traductor.traducir(texto, pares=[a_par[i] for i in idiomas], texto_en_ingles=ya_en_ingles)
        except ValueError as error:
            raise gr.Error(str(error)) from error
        nota = "(texto introducido en inglés, sin pivote)" if ya_en_ingles else f"pivote en {r['segundos_pivote']:.2f} s"
        return r["ingles"], f"**Inglés pivote** {nota}\n\n" + prototipo.tabla_markdown(r)

    filas = traductor.descripcion()
    resumen = "\n".join(
        f"- **{prototipo.NOMBRES_PARES[f['par']]} · {prototipo.NOMBRES_MODELOS[f['modelo']]}**: "
        f"{f['parametros_m']} M parámetros, mejor época {f['epoca']}, chrF de validación {f['chrf_validacion']:.2f}"
        for f in filas
    )
    if traductor.faltantes:
        resumen += "\n\n*No encontrados (no se muestran):* " + ", ".join(traductor.faltantes)

    with gr.Blocks(title="Traducción español → latín / griego") as interfaz:
        gr.Markdown(
            "# Traducción español → latín / griego\n"
            "Español → **inglés** (modelo preentrenado, traducción pivote) → **cada finalista** del proyecto "
            "(búsqueda en haz de tamaño 5). Escribe una oración por línea."
        )
        with gr.Row():
            with gr.Column():
                entrada = gr.Textbox(label="Texto en español", lines=4, placeholder="La niña lee un libro en el jardín.")
                idiomas = gr.CheckboxGroup(opciones_pares, value=opciones_pares, label="Idiomas de destino")
                ya_en_ingles = gr.Checkbox(False, label="El texto ya está en inglés (omitir la traducción pivote)")
                boton = gr.Button("Traducir", variant="primary")
            with gr.Column():
                ingles = gr.Textbox(label="Inglés (pivote)", lines=4, interactive=False)
        resultado = gr.Markdown()
        gr.Examples(EJEMPLOS, inputs=entrada)
        with gr.Accordion("Modelos cargados", open=False):
            gr.Markdown(resumen)
        boton.click(traducir, [entrada, idiomas, ya_en_ingles], [ingles, resultado])
        entrada.submit(traducir, [entrada, idiomas, ya_en_ingles], [ingles, resultado])
    return interfaz


def main(argumentos: list[str] | None = None) -> int:
    analizador = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    analizador.add_argument("--modelos", default="resultados/modelos", help="Carpeta con <par>/<modelo>/ (por defecto, resultados/modelos).")
    analizador.add_argument("--artefactos", default=None, help="Carpeta con los tokenizadores (por defecto, notebooks/).")
    analizador.add_argument("--dispositivo", default=None, help="cuda o cpu (por defecto, cuda si está disponible).")
    analizador.add_argument("--pares", nargs="+", default=["en-la", "en-el"], help="Pares a cargar.")
    analizador.add_argument("--compartir", action="store_true", help="Crear un enlace público temporal (Colab).")
    analizador.add_argument("--puerto", type=int, default=None, help="Puerto local.")
    args = analizador.parse_args(argumentos)

    print("Cargando modelos…")
    try:
        traductor = prototipo.Traductor(args.modelos, carpeta_artefactos=args.artefactos, pares=args.pares, dispositivo=args.dispositivo)
    except prototipo.ErrorPrototipo as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    for f in traductor.descripcion():
        print(f"  {f['par']}/{f['modelo']}: {f['parametros_m']} M, chrF validación {f['chrf_validacion']:.2f}")
    if traductor.faltantes:
        print("  No encontrados:", ", ".join(traductor.faltantes))
    print("Cargando el modelo pivote español → inglés…")
    traductor.pivote(["Hola."])  # precarga, para que la primera traducción no tarde
    construir_interfaz(traductor).launch(share=args.compartir, server_port=args.puerto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
