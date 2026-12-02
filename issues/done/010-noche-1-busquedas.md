# Noche 1: MMAS y línea base en la 4060, búsqueda aleatoria repartida

**Tipo:** HITL (dueño de la GPU y titulares de las cuentas)

## PRD de origen

`issues/prd.md`

## Qué construir

Ejecutar las búsquedas reales. En la 4060: MMAS completo (8 hormigas × 5 iteraciones) sobre inglés → latín, seguido de la línea base por defecto. En paralelo, la búsqueda aleatoria de 40 evaluaciones repartida en 3 fragmentos en Colab (o Azure, según `issues/002-verificar-cuota-gpu-azure.md`). Al terminar, se fusionan todos los JSON.

Ver PRD: sección *Plan de trabajo* (noche 1).

## Criterios de aceptación

- [x] MMAS completa 40 evaluaciones nuevas y su caché y registro de feromona están en Drive.
- [x] La línea base por defecto está evaluada con el mismo presupuesto.
- [x] Los 3 fragmentos de búsqueda aleatoria completan en conjunto 40 evaluaciones.
- [x] La fusión de los JSON termina sin incoherencias de huella (o las incoherencias quedan explicadas).
- [x] Se identifican la mejor configuración de MMAS y los 3 mejores candidatos de la búsqueda aleatoria.

## Cómo se ejecuta

Guía paso a paso por integrante: `issues/instrucciones-noche-1-010.md`. Commits usados: MMAS y defecto `3d189afa298b20062a8ead9003fe2121dd8154b9` (P1, 4060); búsqueda aleatoria `8b96ca9a595a6bdda16d3d5acda06da29dae3317` (3 cuentas de Colab). Ver «Resultados de la noche 1».

## Bloqueado por

- Bloqueado por `issues/done/006-ejecutor-en-colab-o-azure.md` (hecho)
- Bloqueado por `issues/done/008-corrida-piloto.md` (hecho: plan completo)

## Historias de usuario cubiertas

Por número, del PRD de origen:

- Historia de usuario 28
- Historia de usuario 39
- Historia de usuario 41

## Resultados de la noche 1 (2026-12-01)

| Dato | Valor |
|---|---|
| Commit de la noche | MMAS y defecto (P1, 4060): `3d189afa298b20062a8ead9003fe2121dd8154b9`. Búsqueda aleatoria (3 fragmentos, Colab): `8b96ca9a595a6bdda16d3d5acda06da29dae3317`. Mismo código de búsqueda: la única diferencia en `traduccion/busqueda.py` es un retardo opcional de la aptitud falsa que no se activa. |
| MMAS: evaluaciones nuevas / tiempo total / estados distintos de `ok` | 40 / 1 h 40 min / 1 (`rechazado_parametros`) |
| MMAS: mejor aptitud y configuración | **0.195326**: `d_model` 512, `heads` 8, `capas_codificador` 4, `capas_decodificador` 5, `multiplicador_ffn` 4, `dropout` 0.3, `tasa_aprendizaje` 0.0005, `calentamiento` 500, `suavizado_etiquetas` 0.1 |
| Defecto: aptitud | 0.117312 |
| Fragmento 1 (P2): evaluaciones / GPU / tiempo | 14 / Tesla T4 / 22 min de evaluación (rehecho completo con `8b96ca9` el 2026-12-01; la corrida original con `3d189af` quedó fuera, ver notas) |
| Fragmento 2 (P3): evaluaciones / GPU / tiempo | 13 / Tesla T4 / 26 min de evaluación |
| Fragmento 3 (P4): evaluaciones / GPU / tiempo | 13 / Tesla T4 / 22 min de evaluación; 1 `rechazado_parametros` |
| Fusión: archivos / resultados / duplicados / incoherencias | 3 / 40 / 0 / ninguna |
| 3 mejores aleatorios (aptitud y configuración) | 1) **0.195336**: `d_model` 384, `heads` 8, cod. 4, dec. 5, FFN 4, `dropout` 0.1, LR 0.001, calent. 500, suav. 0.1 · 2) **0.193986**: `d_model` 384, `heads` 4, cod. 2, dec. 5, FFN 4, `dropout` 0.2, LR 0.0005, calent. 500, suav. 0.1 · 3) **0.184323**: `d_model` 512, `heads` 4, cod. 4, dec. 2, FFN 2, `dropout` 0.2, LR 0.0005, calent. 500, suav. 0.1 |
| Cortes de Colab durante la noche (si hubo): fragmento / evaluaciones guardadas antes / nuevas después | Fragmento 2: **probable corte** (la ejecución registrada duró 17 min y sus evaluaciones suman 26 min; una sesión cortada no deja registro), reanudado sin repetir evaluaciones (13 en total, 0 duplicados en la fusión); P3 confirma cuántas había antes. Fragmentos 1 y 3: ninguno (las ejecuciones de 0 min del fragmento 1 son relanzamientos que lo encontraron completo en la caché). |

**Notas de la noche 1:**

- **MMAS frente a búsqueda aleatoria: empate técnico.** Mejor MMAS 0.195326, mejor aleatoria 0.195336 (diferencia −0.000010, MMAS − aleatoria). Ambas superan con claridad al defecto (0.117312, ≈ +0.078). Con aptitudes de 2 épocas, la diferencia entre las dos mejores no es significativa; la comparación que cuenta es la del entrenamiento completo y el bootstrap en prueba (issue 011).
- **Cambio de commit:** el 2026-12-01 la guía pasó la noche de `3d189af` a `8b96ca9` cuando MMAS, el defecto y el fragmento 1 ya se habían corrido con `3d189af`. Como la fusión deja fuera los resultados con commit distinto, el fragmento 1 se rehízo con `8b96ca9` y los 3 fragmentos quedaron coherentes entre sí. MMAS y defecto no se fusionan con la búsqueda aleatoria, así que pueden quedar en `3d189af`.
- **Copias de Drive:** la reescritura repetida del fragmento 1 dejó 13 archivos con el mismo nombre (versiones intermedias con 1 a 13 resultados); se movieron a `resultados_viejos/` en Drive y no entraron en la fusión.
- Los 3 mejores aleatorios comparten `calentamiento` 500 y `suavizado_etiquetas` 0.1, igual que la mejor de MMAS.

Resultados en Drive: `resultados/en-la/real/` (`cache_aptitud.json`, `feromona_mmas_semilla0.json`, `defecto_semilla0.json`, los 3 fragmentos y la fusión `aleatoria_semilla0.json`). Siguen el issue 011 (finalistas de latín: defecto, mejor aleatoria tras reevaluar los 3 mejores en la 4060, y mejor de MMAS) y el 012 (griego).
