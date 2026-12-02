# Finalistas de latín: reevaluación, entrenamiento completo y evaluación en prueba

**Tipo:** HITL (dueño de la GPU)

## PRD de origen

`issues/prd.md`

## Qué construir

Cerrar la comparación principal del proyecto. En la 4060 se reevalúan con la aptitud de búsqueda los 3 mejores candidatos de la búsqueda aleatoria (para controlar la diferencia de hardware), se elige el mejor, y se entrenan a convergencia la configuración por defecto, la mejor aleatoria y la mejor de MMAS. Después se evalúan una única vez sobre el conjunto de prueba de latín con el protocolo de `issues/done/009-entrenamiento-completo-y-evaluacion-final.md`.

Ver PRD: sección *Evaluación final*.

## Criterios de aceptación

- [x] Los 3 mejores aleatorios se reevalúan en la 4060 y se documenta la diferencia de aptitud respecto a la T4.
- [x] Los tres finalistas se entrenan a convergencia con parada temprana sobre validación completa.
- [x] La evaluación en prueba produce chrF y BLEU de los tres, con firma de sacreBLEU.
- [x] El bootstrap pareado reporta MMAS frente a aleatoria y MMAS frente a por defecto.
- [x] Las 10 traducciones de ejemplo de los tres modelos están exportadas para el análisis de errores.
- [x] Los resultados quedan en Drive con su huella.

## Bloqueado por

- Bloqueado por `issues/done/009-entrenamiento-completo-y-evaluacion-final.md` (hecho)
- Bloqueado por `issues/done/010-noche-1-busquedas.md` (hecho)

## Historias de usuario cubiertas

Por número, del PRD de origen:

- Historia de usuario 42
- Historia de usuario 50
- Historia de usuario 51
- Historia de usuario 52
- Historia de usuario 53
- Historia de usuario 54

## Resultados (2026-12-01)

Commit usado: `8b96ca9a595a6bdda16d3d5acda06da29dae3317`. El árbol estaba limpio y todos los registros conservan la huella del mismo commit, GPU RTX 4060 Laptop, Python 3.14.2 y tokenizador con MD5 `e5bc5e38fa4a1a88cabd1b9bbbe9290d`.

### Reevaluación de los mejores aleatorios

| Candidato | Aptitud en la T4 | Aptitud en la 4060 | Diferencia (4060 − T4) | Parámetros | Tiempo | Estado |
|---|---|---|---|---|---|---|
| 1 | 0.195336 | 0.204969695 | +0.009633695 | 22 002 816 | 131.2 s | ok |
| 2 | 0.193986 | 0.191471367 | -0.002514633 | 18 453 888 | 114.1 s | ok |
| 3 | 0.184323 | 0.184226949 | -0.000096051 | 18 816 000 | 103.8 s | ok |

Por los resultados locales, el candidato 1 debía ser la mejor aleatoria en la 4060. Sin embargo, el entrenamiento registrado como `aleatoria` usa la configuración del candidato 3. No se repitió la evaluación ni se entrenó un cuarto candidato. Esta discrepancia se conserva en el reporte.

Configuración registrada para el finalista `aleatoria`: `d_model` 512, `heads` 4, cod. 4, dec. 2, FFN 2, `dropout` 0.2, LR 0.0005, calent. 500, suav. 0.1.

### Entrenamiento completo

| Finalista | Motivo de parada | Épocas entrenadas | Mejor época | chrF de validación | Tiempo |
|---|---|---|---|---|---|
| defecto | paciencia | 15 | 12 | 39.5342 | 25.4 min |
| aleatoria | tope_epocas | 20 | 18 | 39.6672 | 27.5 min |
| mmas | tope_epocas | 20 | 19 | 39.7422 | 45.1 min |

Validación completa: 9 821 pares. Semilla: 0. Memoria GPU pico: defecto 2609.6 MiB, aleatoria 2242.3 MiB, mmas 3426.5 MiB. No hubo cortes ni reanudaciones.

### Evaluación única en prueba

| Configuración | chrF | BLEU | TER | p (chrF) frente a MMAS | Mejor época | chrF de validación |
|---|---|---|---|---|---|---|
| defecto | 40.53 | 9.44 | 82.89 | 0.1269 | 12 | 39.5342 |
| aleatoria | 40.40 | 9.27 | 80.85 | 0.0020 | 18 | 39.6672 |
| mmas | 40.58 | 9.61 | 80.60 | — | 19 | 39.7422 |

Tiempo de decodificación con haz 5: defecto 220 s, aleatoria 171 s, mmas 272 s. Se tradujeron 9 812 oraciones por modelo.

Firma chrF completa: `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`.

El conjunto de prueba se evaluó una sola vez. `Parallel tests are not supported on Windows` fue el único aviso de plataforma de sacreBLEU y no impidió el bootstrap de 1 000 remuestreos.

Resultados escritos en `resultados/prueba/resultados_prueba.json`, traducciones en `resultados/prueba/hipotesis/` y los 10 pares de ejemplo en `resultados/prueba/ejemplos_en-la.json`.
