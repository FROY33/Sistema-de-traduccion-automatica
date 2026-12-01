# Flujo de trabajo por integrante

Estado al 2026-11-30:

- **Hechos:** 001, 002, 003, 004, 005, 006, 007, 008 y 009 (en `issues/done/`).
- **013:** 4 de 5 criterios cumplidos.
- **Siguiente en la ruta crítica:** la noche 1 (010). De ella dependen 011, 012, 014 y 015.

## Commits a usar

- **Noche 1 (010):** `8b96ca9a595a6bdda16d3d5acda06da29dae3317` (antes `3d189af`; cambiado el 2026-12-01, mismo código de búsqueda). P1 hace `git checkout --detach` a ese commit; las cuentas de Colab usan el notebook de `main` tal cual, cambiando solo `FRAGMENTO`. Guía: `issues/instrucciones-noche-1-010.md`.
- **Finalistas (011 y 012) desde Colab:** el notebook de `main` con ese mismo `COMMIT` o uno posterior. Incluye el entrenamiento completo, su reanudación tras un corte y la prueba de corte automática.

## P1: dueño de la GPU (ruta crítica)

Todo lo de P1 está en la ruta crítica o necesita la 4060, así que no conviene repartirlo.

1. ~~**[001](done/001-regenerar-artefactos-y-entorno.md):** Regenerar artefactos, entorno con CUDA y subida a Drive.~~ Hecho.
2. ~~**[003](done/003-tracer-bullet-evaluacion-extremo-a-extremo.md):** Tracer bullet de extremo a extremo.~~ Hecho: 126 s por evaluación con el presupuesto real en la 4060.
3. ~~**[008](done/008-corrida-piloto.md):** Corrida piloto.~~ Hecho: 40 × T_medio ≈ 1 h 44 min; decisión: plan completo, sin cambios en ρ, razón τ ni presupuesto.
4. **[010](010-noche-1-busquedas.md):** Noche 1. MMAS (8 × 5) y la línea base en la 4060 mientras la búsqueda aleatoria corre en Colab (ver P2 a P4).
5. **[011](011-finalistas-de-latin.md):** Reevaluar en la 4060 los 3 mejores aleatorios y entrenar a convergencia los finalistas de latín (por defecto, mejor aleatoria y mejor MMAS).
6. **[015](015-extendido-modelo-bidireccional-latin.md):** Objetivo extendido: modelo bidireccional de latín, solo si sobra tiempo.

## P2: MMAS, búsqueda y pruebas

1. ~~004, 005 y 009~~: hechos. ~~Reanudación del entrenamiento completo~~: hecha (2026-11-30, issue 012).
2. **010:** Correr 1 de los 3 fragmentos de búsqueda aleatoria en su cuenta de Colab y luego fusionar los resultados con la verificación de huella.
3. **011:** Fusión y apoyo.

## P3: Colab, Drive y griego

1. ~~**[006](done/006-ejecutor-en-colab-o-azure.md):** Notebook ejecutor de Colab.~~ Hecho (cerrado por acuerdo; el corte real en Colab queda como riesgo aceptado).
2. ~~**[007](done/007-revision-y-submuestra-griego.md):** Revisión de los datos griegos y submuestra fija de 300k.~~ Hecho.
3. **010:** Correr 1 fragmento de búsqueda aleatoria.
4. **[012](012-modelos-de-griego.md):** Modelos de griego en Colab: la configuración por defecto y la mejor de MMAS transferida desde latín, con 6 épocas como máximo. Antes, prueba de humo de `TAREA = "entrenamiento"` en la T4 y verificación del criterio 2 (reanudación tras un corte real).

## P4: resultados y artículo

1. **[013](013-notebook-de-resultados.md):** Solo falta verificar que el artículo compila con las figuras generadas. Puede hacerse ya en Overleaf con las salidas de la aptitud falsa.
2. **[014](014-articulo-ieee.md):** Las secciones de método ya están escritas. Pendiente:
   - Revisar las páginas de las referencias escritas de memoria.
   - Recalcular la tabla de fertilidad (001 ya está hecho).
   - Sustituir el cuerpo de `tab:configuraciones` y `tab:resultados` por `\input{tablas/...}`.
   - Llenar los resultados cuando terminen 011 y 012.

   Bloqueado por 011, 012 y 013.
3. **010:** Correr 1 fragmento de búsqueda aleatoria (cuenta también como su fragmento del issue 006).
4. **Al final:** todos revisan el artículo.

## Cronograma

| Cuándo | P1 (GPU) | P2 | P3 | P4 |
|---|---|---|---|---|
| ~~Día 1~~ | ~~001, 003, piloto 008~~ | ~~009, ajuste de 008~~ | ~~006, 007, verificación de 008~~ | Compilación de 013, referencias de 014 |
| Noche 1 | 010: MMAS en la 4060 | 010: fragmento 1 | 010: fragmento 2 | 010: fragmento 3 |
| Día 2 | 011 | Fusión + apoyo en 011 | 012 | 014: resultados según lleguen |
| Día 2.5 | 015 (opcional) | Revisión final | Revisión final | Cierre de 014 |

**Lo más urgente:** lanzar la noche 1 (010) con el commit `8b96ca9`.
