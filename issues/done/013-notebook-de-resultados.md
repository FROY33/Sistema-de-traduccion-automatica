# Notebook de resultados que exporta figuras y tablas al artículo

**Tipo:** AFK

## PRD de origen

`issues/prd.md`

## Qué construir

P4 puede empezar en cuanto `issues/004-busqueda-mmas-con-aptitud-falsa.md` produzca JSON con la aptitud falsa. Un notebook que lee los resultados fusionados y exporta, como archivos que el artículo incluye: la curva de mejor aptitud frente a número de evaluaciones (MMAS, aleatoria y línea de la configuración por defecto), la evolución de la feromona por hiperparámetro, la tabla de mejores configuraciones, la tabla de resultados en prueba con marcas de significancia, y los ejemplos de traducción. Al final se apunta a los resultados reales sin cambiar el código.

Ver PRD: historias 41, 56 y 64.

## Criterios de aceptación

- [x] Con los JSON de la aptitud falsa, el notebook genera las dos figuras en PDF en la carpeta de figuras del artículo, con los nombres que el artículo espera.
- [x] Genera las tablas de configuraciones y de resultados como fragmentos LaTeX que el artículo puede incluir.
- [x] Cambiar la carpeta de entrada a los resultados reales es el único cambio necesario para regenerar todo.
- [x] Las figuras se leen bien a ancho de columna IEEE (fuentes legibles, leyenda, ejes en español).
- [x] El artículo compila con las figuras generadas sustituyendo los recuadros de marcador. *Comprobado por P2 el 2026-12-01 (ver «Compilación del artículo»).*

## Estado

- Notebook: `notebooks/resultados.ipynb`; lógica y pruebas en `traduccion/resultados.py` y `tests/test_resultados.py`. Datos de ejemplo con aptitud falsa (MMAS y aleatoria con semillas 0–2, la aleatoria de la semilla 0 en 3 fragmentos, y configuración por defecto) en `notebooks/resultados_ejemplo/`.
- Exporta `paper/figuras/convergencia.pdf`, `paper/figuras/feromona.pdf`, `paper/tablas/configuraciones.tex`, `paper/tablas/resultados.tex` y `paper/tablas/ejemplos_en-la.tex` / `ejemplos_en-el.tex` (fragmentos `tabular`, sin `table`). Los PDF y tablas generados con la aptitud falsa no se confirman en git.
- El cambio de carpeta se comprobó con una copia simulada de «resultados reales» (subcarpeta `real`, `prueba/resultados_prueba.json`, `prueba/ejemplos_en-la.json`). El notebook lee los JSON de la búsqueda aleatoria (también por fragmentos) y de la configuración por defecto tal como los escribe el issue 005. El formato de la evaluación en prueba y de los ejemplos (issue 009) aún no existe: el que se espera está documentado en `traduccion/resultados.py`; el issue 009 debe escribirlo así (o adaptar el lector).
- Pendiente:
  - ~~Compilar el artículo.~~ Hecho (2026-12-01, ver abajo).
  - Regenerar con los resultados reales cuando existan (aleatoria, por defecto, prueba, griego).

## Bloqueado por

- Bloqueado por `issues/004-busqueda-mmas-con-aptitud-falsa.md`

## Historias de usuario cubiertas

Por número, del PRD de origen:

- Historia de usuario 41
- Historia de usuario 56
- Historia de usuario 64

## Compilación del artículo (P2, 2026-12-01)

Con los JSON de ejemplo de la aptitud falsa (`CARPETA_ENTRADA = Path("resultados_ejemplo")`), el notebook generó `paper/figuras/convergencia.pdf`, `paper/figuras/feromona.pdf` y `paper/tablas/{configuraciones,resultados,ejemplos_en-la,ejemplos_en-el}.tex`. El artículo compila con `latexmk -pdf main.tex` (pdfLaTeX, TeX Live con `IEEEtran` y el paquete de español de babel): **0 errores, 0 referencias o citas indefinidas, 0 cajas desbordadas**, 5 páginas. Las dos figuras sustituyen a sus recuadros de marcador y se leen bien a ancho de columna.

Cambios en `paper/main.tex`:

- **Tablas generadas:** nuevo macro `\tablaopcional{archivo}{tabla a mano}`, análogo a `\figuraopcional`: si existe `tablas/configuraciones.tex` o `tablas/resultados.tex` (generadas por el notebook) las incluye; si no, deja la tabla escrita a mano. Así el artículo compila siempre, aunque las tablas generadas no estén en git.
- **Ecuación (3) corregida:** decía $\tau_{\min} = \tau_{\max}/a$, pero el código (`traduccion/mmas.py`, `cotas_feromona`) usa $\tau_{\min} = a\,\tau_{\max}$ con $a = 0.1$ (con la fórmula anterior el piso sería 10 veces el techo). Además se partió en dos líneas porque se salía de la columna.
- **Valor de $a$:** se llenó el `\pendiente` con $a = 0.1$ (decisión del issue 008).
- **Tabla del espacio de búsqueda:** `\small` y etiquetas más cortas, porque se salía del margen 24 pt.

Para Overleaf: subir `paper/main.tex`, `paper/referencias.bib` y las carpetas generadas `paper/figuras/` y `paper/tablas/`. Las figuras y tablas siguen sin confirmarse en git hasta que se regeneren con los resultados reales (issue 014): basta con cambiar `CARPETA_ENTRADA` en el notebook a la carpeta `resultados/` descargada de Drive y volver a ejecutarlo.
